from __future__ import annotations

from omnia_infer.core.home.tables import TomlTable


def test_writing_then_reading_round_trips(tmp_path):
    table = TomlTable(tmp_path / "config.toml", "example")
    content = {"text": {"model": "qwen3-4b", "mode": "gpu"}, "names": ["a", "b"]}
    table.write(content)
    assert table.read() == content


def test_writing_keeps_every_other_section(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[server]\nport = 8721\n\n[devices]\nprobe = "cpu"\n', encoding="utf-8")
    TomlTable(config, "example").write({"key": "value"})
    text = config.read_text(encoding="utf-8")
    assert "[server]" in text and "port = 8721" in text
    assert "[devices]" in text and 'probe = "cpu"' in text
    assert "[example]" in text


def test_the_words_of_a_file_are_its_keys_and_the_words_of_its_texts(tmp_path):
    config = tmp_path / "config.toml"
    assert TomlTable.words(config) == set()
    config.write_text('[a."b-c"]\nd = 1\ne = ["x_y", {f = "-text:g*, h.1@cpu"}]\n',
                      encoding="utf-8")
    assert TomlTable.words(config) == {"a", "b-c", "d", "e", "x_y", "f", "-text", "g", "h.1", "cpu"}


def test_a_second_write_replaces_the_first(tmp_path):
    table = TomlTable(tmp_path / "config.toml", "example")
    table.write({"key": "a"})
    table.write({"key": "b"})
    assert table.read() == {"key": "b"}


def test_a_family_write_replaces_every_subtable_and_keeps_the_rest(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[server]\nport = 8721\n\n[x]\na = 1\n\n[x."old"]\nb = 2\n\n'
                      '[x.bare]\nc = 3\n\n[xy]\nkept = true\n\n[[models]]\nid = "m"\n',
                      encoding="utf-8")
    table = TomlTable(config, "x")
    table.write({"a": 5}, subtables={"new.one": {"b": 6}, "two": {}})
    text = config.read_text(encoding="utf-8")
    assert '[x."old"]' not in text and "[x.bare]" not in text
    assert "[server]" in text and "[xy]" in text and "[[models]]" in text
    assert table.read() == {"a": 5, "new.one": {"b": 6}, "two": {}}


def test_a_plain_write_keeps_the_subtables(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[x]\na = 1\n\n[x."kept"]\nb = 2\n', encoding="utf-8")
    TomlTable(config, "x").write({"a": 2})
    assert '[x."kept"]' in config.read_text(encoding="utf-8")


def test_a_table_is_present_only_when_written(tmp_path):
    config = tmp_path / "config.toml"
    assert not TomlTable(config, "x").present()
    config.write_text("[y]\n", encoding="utf-8")
    assert not TomlTable(config, "x").present()
    config.write_text("[x]\n", encoding="utf-8")
    assert TomlTable(config, "x").present() and TomlTable(config, "x").read() == {}


def test_no_file_reads_as_empty(tmp_path):
    assert TomlTable(tmp_path / "config.toml", "example").read() == {}


def test_a_header_with_a_trailing_comment_is_a_section_of_its_own(tmp_path):
    """A family write must keep ``[devices] # hardware`` and its keys (CodeRabbit, #58)."""
    config = tmp_path / "config.toml"
    config.write_text('[x]\na = 1\n\n[x."old"] # gone\nb = 2\n\n[devices] # hardware\n'
                      'max_gpus = 2\n\n[[models]] # one\nid = "m"\n', encoding="utf-8")
    TomlTable(config, "x").write({"a": 3}, subtables={"new": {"c": 4}})
    text = config.read_text(encoding="utf-8")
    assert "[devices] # hardware" in text and "max_gpus = 2" in text
    assert "[[models]] # one" in text and '[x."old"]' not in text
    assert TomlTable(config, "devices").read() == {"max_gpus": 2}
