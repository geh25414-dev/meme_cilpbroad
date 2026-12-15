from pydantic import BaseModel, Field
from typing import List

class MemeSemanticMetadata(BaseModel):
    visual_description: str = Field(
        description="詳細描述畫面中的主體、動作、微表情與視覺反差"
    )
    ocr_and_lyrics: str = Field(
        description="圖片或畫面中出現的所有文字、字幕，若無則填 '無'"
    )
    community_aliases: List[str] = Field(
        description="重點欄位！列出 5~8 個網友在社群(台灣/巴哈/Threads/B站)看到這張圖時最常使用的俗稱、別名、空耳諧音、彈幕黑話或高度聯想的口語詞（即使圖片上沒有寫這些字也要聯想出來，例如：'敷衍拍手', '棒讀', '歐耶耶', '表面笑嘻嘻'）"
    )
    emotion_tags: List[str] = Field(
        description="3到5個精準的情緒與社交情境標籤"
    )
    origin_lore: str = Field(
        description="該迷因的網路文化背景、出處、原作角色或常見使用典故"
    )
    search_summary: str = Field(
        description="一段綜合上述所有資訊的自然語言摘要，專供向量語意搜尋比對使用"
    )