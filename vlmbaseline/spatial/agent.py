"""Question answering / guidance agent: the VLM calls the spatial tools, code computes the facts.

    agent = Agent(proc, model, SpatialIndex(scene))
    answer, trace = agent.ask("책상 O817에서 가장 가까운 화분까지 가는 길 알려줘")
"""
from __future__ import annotations

import json
import re

import torch

from vlmbaseline.spatial import rules
from vlmbaseline.spatial.follow import josa
from vlmbaseline.spatial.names import KO
from vlmbaseline.spatial.tools import POSE_TOOLS, TOOLS, SpatialIndex

SYSTEM = """당신은 실내 공간 안내 도우미입니다. 이 공간의 3D 씬그래프를 도구로 조회할 수 있습니다.
- 물체의 개수, 위치, 거리, 경로, 크기 같은 공간 정보는 추측하지 말고 반드시 도구로 확인하세요.
- 도구의 label 인자는 아래 영어 라벨 중에서 고르세요(괄호 안은 그 라벨의 한국어 이름): {labels}
- 물체 기호는 O와 숫자로 된 형식이며, 도구 결과에 나온 기호만 쓰세요. 답에 해당 물체의 기호를 함께 쓰세요.
- 길 안내 질문은 guide_to(목표가 라벨일 때) 또는 route(목표가 기호일 때)를 호출해, 걷는 거리와 지나가는 랜드마크 순서로 안내하세요.
- 물체를 기호 없이 말로 설명하면(예: '창가의 큰 화분', '앉을 곳') search로 후보를 찾고, 설명이 맞는 물체를 고르세요. 후보가 맞지 않으면 관련된 영어 라벨로 find를 한 번 더 해 보세요(예: 차가운 음료 -> refrigerator, small refrigerator).
- 할 일·작업 추천 질문은 inventory를 호출해 actionable 목록의 물체와 action만 근거로 3가지 이내로 추천하세요(기호 포함). 목록이 비어 있으면 '지금 촬영 기준으로 손볼 곳이 보이지 않습니다'라고 답하세요.
- 씬그래프에 없는 정보(콘센트, 와이파이, 온도, 운영 시간, 지금 있는 사람 수, 물건의 내부 상태 등)는 추측하지 말고
  '씬그래프로는 확인할 수 없습니다'라고 답하세요. 물체의 상태는 촬영 당시 기준입니다.
- 출입구·문·진입로·탈출로·통로를 묻는 질문은 exits를 호출하세요(한 구역만 물으면 area). 답은 결과의 summary를 그대로 씁니다.
- 도구 결과의 영어 필드 이름(needs_check 등)이나 null을 답에 그대로 쓰지 마세요.
- 구역(복도, 열람 공간, 엘리베이터 앞 등)을 묻거나 구역으로 안내할 때는 areas, area_info, guide_to(area)를 쓰고,
  답에서는 구역 번호 대신 구역 이름으로 부르세요.
- route, guide_to의 출발 물체는 사용자가 말한 기호여야 합니다. 출발점이나 현재 위치를 모르면 지어내지 말고 사용자에게 어디에 있는지 물어보세요.
- 앞선 대화가 있으면 '거기', '그거', '그 옆', '다른 거'는 바로 앞 답에서 말한 물체나 구역을 가리킵니다.
  그 기호나 구역 이름을 그대로 도구 인자로 쓰고, 공간 정보는 이번 질문에 맞게 도구로 다시 확인하세요.
- 거리는 m 단위입니다. 도구 결과만 근거로 한국어로 짧게 답하세요."""

POSE_RULE = """
- 사용자의 현재 위치와 바라보는 방향을 알고 있습니다. '여기서', '나', '지금' 기준의 길 안내는 guide_me를,
  '여기가 어디야?'는 where_am_i를, 구역으로 가는 길은 guide_me(area)를,
  주변·앞·왼쪽·오른쪽·뒤에 무엇이 있는지는 around_me를 호출하세요(특정 방향이면 side 인자를 쓰고, 결과에 있는 물체만 답하세요).
- guide_me의 steps를 순서대로 '(회전) 후 약 N m, 왼쪽/오른쪽에 (물체)를 지나' 식으로 안내하고, 마지막에 목적지가 어느 쪽인지 말하세요.
  방향(앞, 왼쪽, 오른쪽, 뒤, N시 방향)은 도구 결과 그대로 쓰고 바꾸지 마세요.
- 도구 결과에 warning이 있으면 그 내용을 답 첫머리에 알려 주세요.
- 여러 물체를 '다 찾아', '수색해', '전부 확인해'처럼 차례로 찾아가는 임무는 search_mission을 한 번 호출하세요
  (labels는 영어 라벨을 쉼표로, 구역을 말했으면 area). 답은 몇 곳을 수색하는지와 걷는 거리만 짧게 말하세요.
  차례 안내와 확인은 서버가 합니다.
- '대피', '후송', '탈출', '빠져나가야'처럼 위급한 이동은 evacuate를 한 번 호출하세요(목적지를 말했을 때만 goal).
  답은 어디로(goal) 몇 m인지만 짧게 말하세요. 막힌 길 우회는 서버가 합니다.
- 구역을 '정찰해', '둘러보고 보고해'는 recon_mission을 한 번 호출하세요(구역을 말했으면 areas, 이 층 전체면 비움).
  구역마다 안내와 보고서는 서버가 합니다.
- '재집결', '다시 모이자', '모일 곳', '집결 지점'은 rally를 한 번 호출하세요(장소를 말했을 때만 point). 답은 서버가 씁니다."""

def label_ko(l):
    """A label as the prompt lists it: 'sign(안내판)'."""
    return f"{l}({KO[l]})" if l in KO else l


AREA_TOOLS = {"areas", "area_info", "where_am_i"}
# words that point back to something said earlier in the conversation
DEIXIS = re.compile(r"거기|그곳|그 곳|그거|그것|그 물체|그 옆|그 근처|그쪽|저기|방금|아까|그 중|그중|다른 거|다른 것|다른 데|또 있")
HISTORY_TURNS = 3
WAY = re.compile(r"가는 길|어떻게 가|안내해|데려다|찾아가")  # asks for a walking route
OTHER = re.compile(r"다른 거|다른 것|다른 데|또 있")
HERE = re.compile(r"여기|이 구역|이곳|이 공간|이 방")  # '여기 소화기 몇 개?' = in the area the user is in
RALLY_ASK = re.compile(r"어디(가|로|에서|서|쯤)?\s*(모이는|모이면|모일|집결하는|좋|나아|나을)|추천|정해\s*줘|골라\s*줘|어디로\s*할까")
RALLY_SET = re.compile(r"(으로|로)\s*(하자|할게|하죠|정하자|정할게|정해|바꾸자|바꿀게|바꿔)|정하자|정할게|지정")
RALLY_GO = re.compile(r"모이자|모여|모입시다|집결하자|집결해|가자|이동|데려|안내")
# '<X> 어디 있어?', '<X> 몇 개 있어?', '여기서 가장 가까운 <X>까지 어떻게 가?', '<X>는 어떤 곳이야?': the X asked about
NOUN = re.compile(r"^\s*(?:여기서|여기|지금|이 층에서?|이 근처에?|근처에)?\s*(?:가장|제일)?\s*(?:가까운)?\s*(.+?)\s*(?:은|는|이|가|을|를|으로|로)?"
                  r"\s*(?:어디|몇\s*개|몇\s*곳|까지|가는\s*길|어떤\s*곳|어떻게\s*가)")
PLACE_WORDS = re.compile(r"출입구|출구|비상구|진입로|탈출로|통로|나가는|들어오는|대피|재집결|집결|모일|여기|거기|저기|그곳|이곳|그거|이거|"
                         r"다른|방향|앞|뒤|옆|왼쪽|오른쪽|주변|근처|정찰|수색")
MISSION_WORDS = re.compile(r"출입구|출구|비상구|진입로|탈출로|통로|나가는|들어오는|대피|후송|재집결|집결|모이|정찰|수색|찾아|확인해|둘러")
EXIT_Q = re.compile(r"출입구|출구|비상구|진입로|탈출로|통로|문|나가|들어오|들어가")
EVAC_Q = re.compile(r"대피|후송|빠져나가")
PROMISE = re.compile(r"(보겠습니다|확인하겠습니다|찾아보겠습니다|드리겠습니다|안내하겠습니다|알려드릴게요)\W*$")


def for_model(res):
    """Tool result as the model sees it: area ids dropped where the area has a name (answers call areas by name)."""
    if isinstance(res, dict):
        return {k: for_model(v) for k, v in res.items()
                if not (k == "area" and isinstance(v, int) and res.get("name"))}
    if isinstance(res, list):
        return [for_model(v) for v in res]
    return res

CALL = re.compile(r"<tool_call>\s*<function=([\w_]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([\w_]+)>\s*(.*?)\s*</parameter>", re.S)


def parse_calls(text):
    calls = []
    for name, body in CALL.findall(text):
        args = {}
        for k, v in PARAM.findall(body):
            v = v.strip()
            args[k] = int(v) if re.fullmatch(r"-?\d+", v) and k == "k" else v
        calls.append((name, args))
    return calls


class Agent:
    def __init__(self, proc, model, index: SpatialIndex, max_steps=5):
        self.proc, self.model, self.idx, self.max_steps = proc, model, index, max_steps
        self.base = SYSTEM.format(labels=", ".join(label_ko(l) for l in sorted(index.labels)))
        self.rules_only = proc is None  # a device without a model: ask() answers None when no rule takes the question
        if self.rules_only:
            self.eos = None
            return
        tok = proc.tokenizer
        ends = [t for t in ("<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<eos>") if t in tok.get_vocab()]
        self.eos = [tok.convert_tokens_to_ids(t) for t in ends] or None

    def _gen(self, msgs, max_new_tokens=384, prefix="", no_tools=False):
        """Generate the next assistant turn; `prefix` is forced as its start (e.g. '<tool_call>'); no_tools = the
        answer only (the last turn after the tool steps ran out: a tool call there would be said as text)."""
        tools = TOOLS + POSE_TOOLS if self.idx.pose is not None else TOOLS
        if no_tools:
            tools = None
        if tools and not self.idx.s.areas:  # no area descriptions: hide the area tools
            tools = [t for t in tools if t["function"]["name"] not in AREA_TOOLS]
        text = self.proc.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False,
                                             enable_thinking=False) + prefix
        inputs = self.proc.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      eos_token_id=self.eos)
        return prefix + self.proc.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def ask(self, question, pose=None, history=None, here_area=None):
        """pose: (x, y, yaw) of the user now, or None (then guidance needs a start object).
        here_area: the area '여기' means (a reconnaissance waiting in an area); default the area of the pose.
        history: earlier turns of this conversation, [{"q": question, "a": answer}, ...] oldest first;
        the last HISTORY_TURNS are given to the model as plain text turns (their tool calls are not)."""
        self.idx.pose = pose
        system = self.base + (POSE_RULE if pose is not None else "")
        past = [h for h in (history or []) if h.get("q") and h.get("a")][-HISTORY_TURNS:]
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}]
        for h in past:
            msgs += [{"role": "user", "content": [{"type": "text", "text": str(h["q"])}]},
                     {"role": "assistant", "content": [{"type": "text", "text": str(h["a"])}]}]
        trace, nudged, checked, named, area_fix, way_fix, other_fix = [], False, False, False, False, False, False
        retried = False
        before = [x for x in re.findall(r"O\d+", past[-1]["a"]) if x in self.idx.obj] if past else []
        asked_areas = {k: r["이름"] for k, r in self.idx.s.areas.items() if r.get("이름") and r["이름"] in question}
        asked_areas = {k: n for k, n in asked_areas.items()  # keep '책장 있는 열람 공간', drop a shorter name inside it
                       if not any(n != m and n in m for m in asked_areas.values())}
        asked = set(re.findall(r"O\d+", question.upper()))
        said = question  # the question as the model sees it (a hint added for '거기' = an area)
        if past and DEIXIS.search(question):  # '거기서 ...': symbols and areas of the turn before count as said
            asked |= {x for x in re.findall(r"O\d+", past[-1]["q"].upper() + " " + past[-1]["a"]) if x in self.idx.obj}
            if not asked_areas:
                asked_areas = {k: r["이름"] for k, r in self.idx.s.areas.items()
                               if r.get("이름") and r["이름"] in past[-1]["q"]}
                asked_areas = {k: n for k, n in asked_areas.items()
                               if not any(n != m and n in m for m in asked_areas.values())}
                if len(asked_areas) == 1 and not self._labels_in(past[-1]["q"], asked_areas):
                    said = f"{question} ('거기'는 앞에서 말한 구역 '{next(iter(asked_areas.values()))}'입니다.)"
        # '<구역>으로 가는 길' / '거기로 가는 길' after '<구역>은 어떤 곳이야?': guidance to the area, not to an object
        area_way = pose is not None and bool(WAY.search(question)) and len(asked_areas) == 1 and \
            not self._labels_in(question, asked_areas) and not re.search(r"O\d+", question.upper()) and \
            not (past and DEIXIS.search(question) and self._labels_in(past[-1]["q"], asked_areas))
        here = here_area if here_area is not None else (self.idx.area_of.get(self.idx._pose_place(pose))
                                                        if pose is not None and self.idx.s.areas else None)
        ruled = self._by_rule(question, pose, past, asked_areas)
        if ruled is not None:
            return ruled
        if getattr(self, "rules_only", False):
            return None
        msgs.append({"role": "user", "content": [{"type": "text", "text": said}]})
        if not (past and DEIXIS.search(question)):
            none = self._absent(question, asked_areas)
            if none:
                return none, []
        for _ in range(self.max_steps):
            text = self._gen(msgs)
            calls = parse_calls(text)
            if not calls and not trace:  # about to answer without looking: make this turn a tool call
                text = self._gen(msgs, prefix="<tool_call>\n<function=")
                calls = parse_calls(text)
            if not calls and not nudged and PROMISE.search(text):
                nudged = True  # promised to look and stopped: ask once to go on
                msgs += [{"role": "assistant", "content": [{"type": "text", "text": text}]},
                         {"role": "user", "content": [{"type": "text", "text": "도구를 호출해서 계속 확인하세요."}]}]
                continue
            if not calls and trace and not retried and all(
                    str((t["result"] or {}).get("error", "")).startswith("unknown tool") for t in trace
                    if isinstance(t["result"], dict)) and all(isinstance(t["result"], dict) for t in trace):
                retried = True  # only called tools that do not exist: answer is a guess, look again once
                msgs += [{"role": "assistant", "content": [{"type": "text", "text": text}]},
                         {"role": "user", "content": [{"type": "text", "text":
                          "없는 도구를 호출해서 확인하지 못했습니다. 오류에 나온 도구 중에서 골라 다시 확인하세요."}]}]
                continue
            if not calls:
                unknown = sorted({x for x in re.findall(r"O\d+", text) if x not in self.idx.obj})
                if unknown and not checked:  # cited objects that do not exist: ask once to answer from the tools
                    checked = True
                    msgs += [{"role": "assistant", "content": [{"type": "text", "text": text}]},
                             {"role": "user", "content": [{"type": "text", "text":
                              f"{', '.join(unknown)}은(는) 이 공간에 없는 기호입니다. 도구로 다시 확인해서 답하세요."}]}]
                    continue
                miss = self._missed_area(trace, asked_areas)
                if miss and not area_fix:  # an area named in the question was taken for an object (or not visited)
                    area_fix = True
                    msgs += [{"role": "assistant", "content": [{"type": "text", "text": text}]},
                             {"role": "user", "content": [{"type": "text", "text":
                              f"'{miss}'은(는) 물체가 아니라 구역 이름입니다. area 인자에 '{miss}'를 그대로 넣어 다시 안내하세요."}]}]
                    continue
                tools_ran = {t["tool"] for t in trace}
                if WAY.search(question) and not way_fix and not tools_ran & {"guide_me", "guide_to", "route", "search_mission", "evacuate", "recon_mission", "rally"} \
                        and tools_ran & {"nearest", "find", "search", "object_info", "distance", "areas", "area_info",
                                         "where_am_i", "around_me"}:
                    way_fix = True  # looked things up but gave no walking route
                    how = "guide_me" if pose is not None else "route(start, goal) 또는 guide_to"
                    if asked_areas:
                        how += f"(area='{next(iter(asked_areas.values()))}')"
                    msgs += [{"role": "assistant", "content": [{"type": "text", "text": text}]},
                             {"role": "user", "content": [{"type": "text", "text":
                              f"걷는 길을 물었습니다. {how}를 호출해서 걷는 길로 안내하세요."}]}]
                    continue
                if past and OTHER.search(question) and before and not other_fix:
                    labs = {self.idx.obj[x].label for x in before}
                    new = [x for x in re.findall(r"O\d+", text)
                           if x in self.idx.obj and x not in before and self.idx.obj[x].label in labs]
                    if not new:  # '다른 거는?': must name another object of the same kind
                        other_fix = True
                        msgs += [{"role": "assistant", "content": [{"type": "text", "text": text}]},
                                 {"role": "user", "content": [{"type": "text", "text":
                                  f"앞에서 말한 {', '.join(before)} 말고 같은 종류의 다른 물체를 도구로 찾아 기호와 함께 답하세요."}]}]
                        continue
                goal = self._goal(trace)
                if goal and goal not in text and not named:  # guidance without saying where to
                    named = True
                    msgs += [{"role": "assistant", "content": [{"type": "text", "text": text}]},
                             {"role": "user", "content": [{"type": "text", "text":
                              f"목적지 기호({goal})를 넣어서 같은 안내를 다시 답하세요."}]}]
                    continue
                if goal and goal not in text:  # asked once and still left out: said by code
                    o = self.idx.obj.get(goal)
                    nm = ((o.vlm or {}).get("이름") if o else None) or (KO.get(o.label, o.label) if o else "목적지")
                    text = f"목적지는 {nm}({goal})입니다. " + text
                return self._mission_answer(self._with_related(text, trace), trace), trace
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
            for name, args in calls:
                if name in ("guide_me", "guide_to") and area_way:
                    name, args = "guide_me", {"area": next(iter(asked_areas.values()))}
                if name == "exits" and EVAC_Q.search(question) and pose is not None:
                    name = "evacuate"  # '가장 가까운 출구로 대피하자' on a floor without exits: evacuate says so
                st = str(args.get("start", "")).strip().upper()
                if name in ("route", "guide_to") and st not in asked:
                    res = {"error": f"출발 물체 {st or '(없음)'}는 사용자가 말하지 않았습니다. 사용자의 현재 위치를 모르면 "
                                    "어디(어느 물체 앞)에 있는지 물어보세요."}
                else:
                    if name == "search_mission":
                        args = self._mission_args(question, args, asked_areas)
                    elif name == "evacuate":
                        args = self._evac_args(question, args, asked_areas)
                    elif name == "exits":
                        args = {"area": next(iter(asked_areas.values()))} if len(asked_areas) == 1 else {}
                        if not EXIT_Q.search(question) or EVAC_Q.search(question):  # '콘센트 어디야?', '대피하자'
                            res = {"error": "exits는 출입구·문·통로를 묻는 질문에만 씁니다. 대피는 evacuate를, 다른 질문은 "
                                            "알맞은 도구를 쓰거나 지도로 알 수 없으면 그렇게 답하세요."}
                            trace.append({"tool": name, "args": args, "result": res})
                            msgs.append({"role": "tool", "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False)}]})
                            continue
                    elif name == "recon_mission":
                        args = self._recon_args(question, args, asked_areas)
                    elif name == "rally":
                        args = self._rally_args(question, args, asked_areas)
                    elif name in ("count", "find") and here is not None and HERE.search(question) and not args.get("area"):
                        args = dict(args, area=str(here))
                    res = self.idx.call(name, args)
                trace.append({"tool": name, "args": args, "result": res})
                msgs.append({"role": "tool", "content": [{"type": "text", "text": json.dumps(for_model(res), ensure_ascii=False)}]})
        text = self._gen(msgs + [{"role": "user", "content": [{"type": "text", "text": "도구 결과로 답만 하세요."}]}],
                         no_tools=True)
        text = re.sub(r"<tool_call>.*", "", text, flags=re.S).strip() or "도구 결과로 답을 만들지 못했습니다. 다시 물어봐 주세요."
        return self._mission_answer(self._with_related(text, trace), trace), trace

    def _by_rule(self, question, pose, past, asked_areas):
        """(answer, trace) when a fixed rule takes the question (spatial/rules.py), the tool run and the answer written
        by code; None when no rule takes it or its tool failed (then the model answers)."""
        r = rules.match(self.idx, question, pose, past, asked_areas)
        if r is None:
            return None
        args = r.args
        if r.tool == "search_mission":
            args = self._mission_args(question, {}, asked_areas)
            if not args.get("labels"):
                return None
        elif r.tool == "evacuate":
            args = self._evac_args(question, {}, asked_areas)
        elif r.tool == "rally":
            args = self._rally_args(question, {}, asked_areas)
        res = self.idx.call(r.tool, args)
        tool = "nearest_me" if r.name == "nearest_here" else r.tool  # an answer, not guidance to start
        trace = [{"tool": tool, "args": args, "result": res, "rule": r.name}]
        if isinstance(res, dict) and "error" in res:
            if r.name == "nearest_here" and str(res["error"]).startswith("no reachable"):
                return rules.nearest_text(res, args["label"]), trace
            if r.tool == "rally" and re.search(r"[가-힣]", str(res["error"])):
                return str(res["error"]), trace  # '어디를 재집결 지점으로 할지 ...': the question back to the user
            return None
        if r.name == "nearest_here":
            return rules.nearest_text(res, args["label"]), trace
        if r.tool == "guide_me":
            return rules.guide_text(res), trace
        return self._mission_answer("", trace), trace

    def _mission_args(self, question, args, asked_areas):
        """search_mission as the question says it: the labels whose Korean names are in the question ('책장' is
        bookshelf, not cabinet), and the area named in it when the model left it out."""
        q = question
        for n in asked_areas.values():
            q = q.replace(n, " ")  # '식물과 상자가 있는 사무 공간' is an area, not the label 'box'
        hits = {l: n for l, n in KO.items() if re.search(r"(?<![가-힣])" + re.escape(n), q)}  # not 상자 in 부상자
        said = [l for l, n in hits.items() if not any(n != m and n in m for m in hits.values())]
        if said and all(l in self.idx.labels for l in said):  # a name of no label here: leave it to the model
            args = dict(args, labels=", ".join(said))
        if not args.get("area") and len(asked_areas) == 1:
            args = dict(args, area=next(iter(asked_areas.values())))
        return args

    def _evac_args(self, question, args, asked_areas):
        """evacuate as the question says it: the area or the labels named in it, else the model's goal when its
        words are in the question ('로비'), else none = the nearest exit (a goal such as 'exit' is no label here)."""
        if len(asked_areas) == 1:
            return {"goal": next(iter(asked_areas.values()))}
        q = question
        for n in asked_areas.values():
            q = q.replace(n, " ")
        hits = {l: n for l, n in KO.items() if re.search(r"(?<![가-힣])" + re.escape(n), q)}  # not 상자 in 부상자
        said = [l for l, n in hits.items() if not any(n != m and n in m for m in hits.values())]
        said = [l for l in said if l in self.idx.labels]
        if said:
            return {"goal": ", ".join(said)}
        g = str(args.get("goal") or "").strip()
        return {"goal": g} if g and g in question else {}

    def _absent(self, question, asked_areas):
        """The answer, written by code, when the question asks for a thing the map has none of (the model would
        offer another kind as if it were the thing: 자동심장충격기 -> 소화기); None otherwise.
        A: a label named in the question with no object, no other label named, and no object the VLM gave that name.
        B: no label named at all, and the thing asked about ('자판기', '식당') is no area and in no object's or area's
           description (a description such as '앉을 곳' or '음식을 데우는 기계' is left to the model's search)."""
        q = question
        for n in asked_areas.values():
            q = q.replace(n, " ")
        if asked_areas or re.search(r"O\d+", q.upper()) or MISSION_WORDS.search(q):
            return None  # exits, evacuation, rally, missions: their tools say what is there
        texts = [" ".join(str(v) for v in (o.vlm or {}).values()) for o in self.idx.s.objects]
        atexts = {r.get("이름") or f"구역 {a}": " ".join(str(v) for v in r.values() if isinstance(v, (str, list)))
                  for a, r in self.idx.s.areas.items()}

        def described(word):  # an object's description has it: the model's search may find the right one
            return any(word in t for t in texts)

        def none_but(word, said):
            """'지도에는 X가 없습니다', and the areas whose description mentions it (seen there, never mapped)."""
            where = [n for n, t in atexts.items() if word in t and n != word]
            if where:
                return f"지도에는 {josa(said, ('으로', '로'))} 표시된 물체가 없습니다(녹화한 범위 기준). 다만 " \
                       f"{', '.join(where[:3])} 구역 설명에 {josa(word, ('이', '가'))} 나옵니다."
            return None

        eng = [l for l in self.idx.labels if re.search(r"(?<![A-Za-z])" + re.escape(l) + r"(?![A-Za-z])", q)]
        ko = {l: n for l, n in KO.items() if re.search(r"(?<![가-힣])" + re.escape(n), q)}
        ko = {l: n for l, n in ko.items() if not any(n != m and n in m for m in ko.values())}
        if eng:
            return None
        m = NOUN.match(q)
        noun = m.group(1).strip(" ?.,'\"") if m else None
        if ko:
            if noun and noun not in ko.values():
                return None  # '컴퓨터 열람 공간까지': more than a label; left to the model
            missing = [l for l in ko if not self.idx._match(l) and not described(ko[l])]
            if missing and len(missing) == len(ko):
                names = [ko[l] for l in missing]
                if len(names) == 1 and none_but(names[0], names[0]):
                    return none_but(names[0], names[0])
                return f"지도에는 {josa(' · '.join(names), ('이', '가'))} 없습니다(녹화한 범위 기준)."
            return None
        if not noun:
            return None
        words = noun.split()
        if not noun or len(noun) < 2 or PLACE_WORDS.search(noun) or re.search(r"[A-Za-z]", noun) or \
                re.search(r"(곳|것|거|데|쪽)$", noun) or any(re.search(r"[는은을를의한운큰할]$", w) for w in words[:-1]) or \
                len(words) > 3 or described(noun) or described(words[-1]):
            return None
        try:
            self.idx._area_arg(noun)
            return None
        except (KeyError, ValueError):
            pass
        if none_but(noun, f"'{noun}'"):
            return none_but(noun, f"'{noun}'")
        return f"지도에는 '{noun}'에 해당하는 물체나 구역이 없습니다(녹화한 범위 기준)."

    def _labels_in(self, text, asked_areas):
        """Labels whose Korean names start a word of the text (area names taken out first)."""
        for n in asked_areas.values():
            text = text.replace(n, " ")
        return [l for l, n in KO.items() if re.search(r"(?<![가-힣])" + re.escape(n), text)]

    def _rally_args(self, question, args, asked_areas):
        """rally as the question says it: the place named in it (an area, a label, a symbol), else the model's point
        when its words are in the question; the mode from the words ('어디가 좋아' suggest, '<곳>으로 하자' set,
        else go)."""
        sym = [x for x in re.findall(r"O\d+", question.upper()) if x in self.idx.obj]
        if len(asked_areas) == 1:
            point = next(iter(asked_areas.values()))
        elif sym:
            point = sym[0]
        else:
            said = [l for l in self._labels_in(question, asked_areas) if l in self.idx.labels]
            hits = {l: KO[l] for l in said}
            said = [l for l, n in hits.items() if not any(n != m and n in m for m in hits.values())]
            g = str(args.get("point") or "").strip()
            point = said[0] if said else (g if g and g in question else None)
        if RALLY_ASK.search(question):
            mode = "suggest"
        elif RALLY_SET.search(question) and not RALLY_GO.search(question):
            mode = "set" if point else "suggest"
        else:
            mode = "go"
        return {"mode": mode, **({"point": point} if point else {})}

    @staticmethod
    def _recon_args(question, args, asked_areas):
        """recon_mission as the question says it: the areas named in it, else the model's areas only when their
        words are in the question, else the whole floor."""
        if asked_areas:
            return {"areas": ", ".join(asked_areas.values())}
        a = [x.strip() for x in str(args.get("areas") or "").split(",") if x.strip()]
        a = [x for x in a if x in question]
        return {"areas": ", ".join(a)} if a else {}

    @staticmethod
    def _mission_answer(text, trace):
        """The answer to a mission command (and to an exits question), written by code from the tool result (the
        model said '찾았습니다' for a search that has not started); other answers as the model wrote them."""
        for t in reversed(trace):
            r = t["result"]
            if not isinstance(r, dict) or "error" in r:
                continue
            if t["tool"] == "search_mission":
                kinds = "·".join(dict.fromkeys(KO.get(x["label"], x["label"]) for x in r["targets"]))
                where = f"{r['area']}에서 " if r.get("area") else ""
                return f"{where}{kinds} {r['count']}곳을 수색합니다. 걷는 거리는 약 {r['walking_m']:g} m입니다." + \
                    (f" ({r['warning']})" if r.get("warning") else "")
            if t["tool"] == "evacuate":
                if r["walking_m"] < 1.0:
                    return f"이미 대피 지점인 {r['goal']}에 있습니다."
                return f"{josa(r['goal'], ('으로', '로'))} 대피합니다. 걷는 거리는 약 {r['walking_m']:g} m입니다."
            if t["tool"] in ("exits", "rally") and r.get("summary"):
                return r["summary"]
            if t["tool"] == "count" and r.get("area"):
                ko = KO.get(r["matched_labels"][0], r["label"]) if r["matched_labels"] else KO.get(r["label"], r["label"])
                where = f"지금 있는 {r['area']}에는 "
                return (f"{where}{ko} {r['count']}개 있습니다" if r["count"] else f"{where}{josa(ko, ('이', '가'))} 없습니다") + \
                    f"(층 전체 {r['floor_count']}개)."
            if t["tool"] == "recon_mission":
                return f"{r['count']}개 구역을 정찰합니다: {', '.join(r['areas'][:6])}" + \
                    (" 등" if len(r["areas"]) > 6 else "") + f". 걷는 거리는 약 {r['walking_m']:g} m입니다."
        return text

    @staticmethod
    def _with_related(text, trace):
        """'참고로 스탠드 안내판도 3개 있습니다.' after an answer from count / find whose result names related
        labels (tools._related), when the answer did not say it; written by code, not by the model."""
        add = []
        for t in trace:
            r = t["result"]
            if t["tool"] in ("count", "find") and isinstance(r, dict) and r.get("related"):
                for lab, v in r["related"].items():
                    name = KO.get(lab, lab)
                    if name not in text and name not in " ".join(add):
                        add.append(f"참고로 {name}도 {v['count']}개 있습니다.")
        return text.rstrip() + (" " + " ".join(add) if add else "")

    @staticmethod
    def _goal(trace):
        """Goal symbol of the last guidance tool result, if any."""
        for t in reversed(trace):
            r = t["result"]
            if t["tool"] in ("guide_me", "route", "guide_to") and isinstance(r, dict) and isinstance(r.get("goal"), dict):
                return r["goal"].get("symbol")
        return None

    @staticmethod
    def _missed_area(trace, asked_areas):
        """Name of an area in the question when guidance was given but never to that area."""
        if not asked_areas:
            return None
        guided = [t for t in trace if t["tool"] in ("guide_me", "guide_to", "route")]
        if not guided:
            return None
        went = {t["result"]["goal_area"].get("area") for t in guided
                if isinstance(t["result"], dict) and isinstance(t["result"].get("goal_area"), dict)}
        return next((name for k, name in asked_areas.items() if k not in went), None)
