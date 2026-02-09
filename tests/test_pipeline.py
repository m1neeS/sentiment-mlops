import pytest
import pandas as pd
from src.data.preprocess import clean_text, preprocess_dataframe

# test 1 = apakah clean_text menghapus HTML?
def test_clean_text_removes_html():
    text = "<p>This is a <b>great</b> movie!</p>"
    result = clean_text(text)
    # pastikan gada < dan > dihasil
    assert "<" not in result
    assert ">" not in result


# test 2 = apakah clean_text menghapus url
def test_clean_text_removes_url():
    text = "Check out https://example.com for more"
    result = clean_text(text)
    assert "https" not in result


# test 3 = apakah clean text bikin lowecase
def test_clean_text_lowercase():
    text = "THIS IS UPPERCASE"
    result = clean_text(text)
    assert result == "this is uppercase"

# test 4 = apakah clean_text menghapus spasi berlebih
def test_clean_text_collapses_whitespaces():
    text = "too many   spaces"
    result = clean_text(text)
    assert "  " not in result


# test 5 = apakah preprogress dataframe tambah kolom baru
def test_preprogress_adds_clean_column():
    # bikin data palsu untuk text
    df = pd.DataFrame({
        "text": ["<p>Great movie!</p>", "Terrible <b>film</b> really bad"],
        "label": [1, 0],
    })

    result = preprocess_dataframe(df)
    # pastikan kolom text_clean ada
    assert "text_clean" in result.columns


# test 6 = apakah preprocess hapus teks pendek
def test_preprocess_removes_short_texts():
    df = pd.DataFrame({
        "text": ["<p></p>", "This is a proper movie review with enough words"],
        "label": [0, 1],
    })
    result = preprocess_dataframe(df)
    # Baris pertama harusnya dihapus karena terlalu pendek
    assert len(result) == 1

# test 7 = apakah config error kalau file gak ada
def test_config_missing_raises_error():
    from src.utils.helpers import load_config
    with pytest.raises(FileNotFoundError):
        load_config("file_yang_gak_ada.yaml")