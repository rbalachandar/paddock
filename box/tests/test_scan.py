from paddock_box.forward import scan_for_secret


def test_scan_finds_key_and_key_shaped_strings_without_printing_them(tmp_path):
    (tmp_path / "ok.json").write_text('{"a": 1}')
    (tmp_path / "leak.txt").write_text("header Authorization: Bearer REAL-KEY-123")
    (tmp_path / "shaped.log").write_text("x sk-abcdefghijklmnopqrstuv y")
    hits = scan_for_secret([tmp_path], "REAL-KEY-123")
    assert sorted(h.rsplit("/", 1)[1] for h in hits) == ["leak.txt", "shaped.log"]
    assert all("REAL-KEY" not in h for h in hits)
    assert scan_for_secret([tmp_path / "ok.json"], "REAL-KEY-123") == []
