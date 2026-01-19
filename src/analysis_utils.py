import pandas as pd
from jiwer import process_words

def load_preds(base_csv_path: str, ft_csv_path: str):
    """
    Load base and fine-tuned per-utterance prediction CSVs.
    Expected columns:
      idx, ref, hyp, ref_norm, hyp_norm, duration_sec
    """
    base_df = pd.read_csv(base_csv_path)
    ft_df = pd.read_csv(ft_csv_path)
    return base_df, ft_df


def add_edit_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds per-utterance edit statistics using jiwer.process_words.

    Requires columns:
      ref_norm, hyp_norm

    Adds columns:
      sub, ins, del, hits, ref_words_jiwer, edit_distance
    """
    subs, ins, dels, hits, ref_words, edit_dist = [], [], [], [], [], []

    for r, h in zip(df["ref_norm"], df["hyp_norm"]):
        out = process_words(r, h)
        subs.append(out.substitutions)
        ins.append(out.insertions)
        dels.append(out.deletions)
        hits.append(out.hits)

        rw = out.hits + out.substitutions + out.deletions
        ref_words.append(rw)
        edit_dist.append(out.substitutions + out.insertions + out.deletions)

    out_df = df.copy()
    out_df["sub"] = subs
    out_df["ins"] = ins
    out_df["del"] = dels
    out_df["hits"] = hits
    out_df["ref_words_jiwer"] = ref_words
    out_df["edit_distance"] = edit_dist
    return out_df


def corpus_wer(df: pd.DataFrame) -> float:
    """
    Corpus-level WER computed from edit statistics.
    """
    return float(df["edit_distance"].sum() / df["ref_words_jiwer"].sum())


def error_type_totals(base_df: pd.DataFrame, ft_df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize total substitutions / deletions / insertions.
    """
    summary = pd.DataFrame({
        "base_total": [
            int(base_df["sub"].sum()),
            int(base_df["del"].sum()),
            int(base_df["ins"].sum()),
        ],
        "ft_total": [
            int(ft_df["sub"].sum()),
            int(ft_df["del"].sum()),
            int(ft_df["ins"].sum()),
        ],
    }, index=["substitutions", "deletions", "insertions"])

    summary["delta"] = summary["base_total"] - summary["ft_total"]
    return summary


def merge_base_ft(base_df: pd.DataFrame, ft_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge base and fine-tuned outputs by idx for example-level comparison.
    """
    merged = base_df[[
        "idx", "ref", "hyp", "edit_distance", "sub", "ins", "del"
    ]].merge(
        ft_df[[
            "idx", "hyp", "edit_distance", "sub", "ins", "del"
        ]],
        on="idx",
        suffixes=("_base", "_ft")
    )

    merged["delta_edits"] = (
        merged["edit_distance_base"] - merged["edit_distance_ft"]
    )
    return merged
