from microlm.tokenizer import BOT, END, PAD, SPECIALS, UNK, USER, Tokenizer, split


def test_split_lowercases_and_separates_punctuation():
    assert split("Hello, World!") == ["hello", ",", "world", "!"]
    assert split("don't stop") == ["don't", "stop"]
    assert split("x2 = 10.") == ["x2", "=", "10", "."]


def test_build_puts_specials_first_and_sorts_by_frequency():
    tok = Tokenizer.build(["a b b", "b c"])
    assert tok.vocab[:5] == SPECIALS
    # b appears 3 times, a and c once; ties fall back to alphabetical.
    assert tok.vocab[5:] == ["b", "a", "c"]
    assert tok.pad_id == tok.stoi[PAD]
    assert tok.unk_id == tok.stoi[UNK]
    assert (tok.user_id, tok.bot_id, tok.end_id) == (tok.stoi[USER], tok.stoi[BOT], tok.stoi[END])


def test_min_count_drops_rare_words():
    tok = Tokenizer.build(["a a b"], min_count=2)
    assert "a" in tok.stoi
    assert "b" not in tok.stoi


def test_encode_maps_unknown_words_to_unk():
    tok = Tokenizer.build(["hello there"])
    ids = tok.encode("hello stranger")
    assert ids == [tok.stoi["hello"], tok.unk_id]
    assert tok.encode("hello stranger", add_unk=False) == [tok.stoi["hello"]]


def test_decode_spaces_punctuation_and_capitalises():
    tok = Tokenizer.build(["hi , how are you ? i'm fine . ( ok )"])
    text = tok.decode(tok.encode("hi, how are you? i'm fine. (ok)"))
    assert text == "Hi, how are you? I'm fine. (ok)"


def test_decode_skips_specials_and_bad_ids():
    tok = Tokenizer.build(["hello"])
    ids = [tok.user_id, tok.stoi["hello"], tok.end_id, -1, 10_000]
    assert tok.decode(ids) == "Hello"


def test_save_and_load_round_trip(tmp_path):
    tok = Tokenizer.build(["one two three"])
    path = tmp_path / "tok.json"
    tok.save(str(path))
    again = Tokenizer.load(str(path))
    assert again.vocab == tok.vocab
    assert len(again) == len(tok)
