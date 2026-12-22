from zipfile import ZipFile
import re
import pandas as pd

def load_english(path):
    with ZipFile(path) as archive:
        with archive.open('hp_book1_rewrites_by_paragraph.xlsx') as handle:
            hp_par = pd.read_excel(handle)
        with archive.open('time_wizard_series_sentences.xlsx') as handle:
            tw_sent = pd.read_excel(handle)
    def split_english_sentences(text: str):
        """
        Split English paragraph into sentences with a light heuristic.
        Returns a list of sentences (strings).
        """
        if not isinstance(text, str):
            return []
        t = text.strip()
        if not t:
            return []

        # Normalize whitespace
        t = re.sub(r"\s+", " ", t)

        # Protect common abbreviations: replace "." with "<DOT>"
        abbr = [
            "Mr", "Mrs", "Ms", "Dr", "Prof", "Sr", "Jr",
            "St", "vs", "etc", "e.g", "i.e",
            "No", "Vol", "Ch", "Fig"
        ]
        for a in abbr:
            t = re.sub(rf"\b{re.escape(a)}\.", f"{a}<DOT>", t)

        # Protect initials like "J. K. Rowling"
        t = re.sub(r"\b([A-Z])\.", r"\1<DOT>", t)

        # Split on sentence-ending punctuation followed by space + capital/quote/bracket
        parts = re.split(r'(?<=[.!?])\s+(?=["(\[]?[A-Z])', t)

        # Restore dots and clean
        sents = []
        for p in parts:
            p = p.replace("<DOT>", ".").strip()
            if p:
                sents.append(p)

        return sents

    # hp_par has: Book, Paragraph, HP Source, Text
    hp_tmp = hp_par.copy()
    hp_tmp["Text"] = hp_tmp["Text"].fillna("").astype(str)

    hp_tmp["sent_list"] = hp_tmp["Text"].map(split_english_sentences)
    hp_sents = hp_tmp.explode("sent_list").rename(columns={"sent_list": "text"}).copy()

    hp_sents["text"] = hp_sents["text"].fillna("").astype(str).str.strip()
    hp_sents = hp_sents[hp_sents["text"].str.len() > 0].copy()

    # Add labels
    hp_sents["y"] = 1
    hp_sents["lang"] = "en"

    # Optional: sentence index inside paragraph
    hp_sents["sent_idx_in_par"] = hp_sents.groupby(["Book", "Paragraph"]).cumcount() + 1

    # Keep useful columns
    df_en_rewrite = hp_sents[["lang", "text", "y", "Book", "Paragraph", "HP Source", "sent_idx_in_par"]].reset_index(drop=True)


    # tw_sent column is sentence_text
    tw_tmp = tw_sent.copy()
    tw_tmp["sentence_text"] = tw_tmp["sentence_text"].fillna("").astype(str).str.strip()
    tw_tmp = tw_tmp[tw_tmp["sentence_text"].str.len() > 0].copy()

    df_en_orig = tw_tmp.rename(columns={"sentence_text": "text"}).copy()
    df_en_orig["y"] = 0
    df_en_orig["lang"] = "en"

    # Keep useful meta columns too
    keep_cols = ["lang", "text", "y", "book_name", "chapter_number", "paragraph_number", "sentence_number", "sentence_id"]
    df_en_orig = df_en_orig[[c for c in keep_cols if c in df_en_orig.columns]].reset_index(drop=True)


    df_en = pd.concat([df_en_orig, df_en_rewrite], ignore_index=True)


    return df_en[["text", "lang", "y"]]
