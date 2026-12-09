"""
answer_retrieval.py
-------------------
Loads the Q&A dataset (CSV) and returns answers.

NO answer is hard-coded in the code: every answer lives in
dataset/questions.csv. To teach the bot something new, add a new row to the CSV
and restart the bot - no code change is needed.
"""

from pathlib import Path
from typing import List

import pandas as pd

REQUIRED_COLUMNS = ["question", "answer", "intent"]


class AnswerStore:
    def __init__(self, csv_path):
        self.csv_path = Path(csv_path)
        self.data = self._load()

    def _load(self) -> pd.DataFrame:
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.csv_path}")

        df = pd.read_csv(self.csv_path, encoding="utf-8")
        df.columns = [c.strip().lower() for c in df.columns]

        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Dataset is missing column(s): {missing}")

        df = df[REQUIRED_COLUMNS].dropna()                                            
        for col in REQUIRED_COLUMNS:
            df[col] = df[col].astype(str).str.strip()
        df = df[(df["question"] != "") & (df["answer"] != "")]
        df = df.drop_duplicates(subset=["question"]).reset_index(drop=True)

        if df.empty:
            raise ValueError("Dataset is empty.")
        return df

                                                                              
    @property
    def questions(self) -> List[str]:
        return self.data["question"].tolist()

    @property
    def intents(self) -> List[str]:
        return self.data["intent"].tolist()

    def get_answer(self, index: int) -> str:
        """ANSWER RETRIEVAL: answer text of the dataset row `index`."""
        return self.data.loc[index, "answer"]

    def get_question(self, index: int) -> str:
        return self.data.loc[index, "question"]

    def get_intent(self, index: int) -> str:
        return self.data.loc[index, "intent"]

    def __len__(self) -> int:
        return len(self.data)
