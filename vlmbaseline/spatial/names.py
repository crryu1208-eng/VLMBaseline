"""Korean names of the export labels, for sentences built in code (announcements while walking)
and for the labels in the agent prompt; a tool also takes the Korean name for its label.
(bench_qa.KO is the benchmark's own list and stays as it is: its order picks the questions.)"""

KO = {"air conditioner": "에어컨", "air purifier": "공기청정기", "armchair": "안락의자", "bench": "벤치",
      "bicycle": "자전거", "blank monitor": "꺼진 모니터", "book": "책", "bookshelf": "책장", "box": "상자",
      "cabinet": "수납장", "cart": "카트", "ceiling light": "천장 조명", "chair": "의자", "coffee machine": "커피 머신",
      "coffee table": "낮은 탁자", "computer": "컴퓨터", "desk": "책상", "document": "문서", "door": "문",
      "drawer": "서랍", "elevator": "엘리베이터", "filing cabinet": "서류 캐비닛", "fire alarm": "화재 경보기",
      "fire extinguisher": "소화기", "folder": "서류철", "glass door": "유리문", "image sign": "그림 표지판",
      "keyboard": "키보드", "lamp": "스탠드 조명", "locker": "사물함", "microwave": "전자레인지", "monitor": "모니터",
      "name plate": "명패", "notice": "게시물", "office chair": "사무용 의자", "paper": "종이", "partition": "파티션",
      "plant": "식물", "potted plant": "화분", "printer": "프린터", "refrigerator": "냉장고", "screen": "화면",
      "shelf": "선반", "sign": "안내판", "sign stand": "스탠드 안내판", "small refrigerator": "소형 냉장고",
      "sticky note": "메모지", "table": "테이블", "trash can": "쓰레기통", "whiteboard": "화이트보드", "window": "창문"}

# other Korean words for a label (KO gives the one name said in sentences)
ALIAS = {"표지판": "sign"}

# labels also worth naming when a label is asked: 'sign stand' (a sign on a stand) beside 'sign'
RELATED = {"sign": ("sign stand",)}
