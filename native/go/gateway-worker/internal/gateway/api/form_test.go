package api

import "testing"

func TestATranscriptionFormNamesItsModelAsPythonReadsIt(t *testing.T) {
	form := "--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n" +
		"RIFF--b-not-a-delimiter\r\n--b\r\nContent-Disposition: form-data; name=\"model\"\r\n" +
		"\r\nstt-model\r\n--b\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nsecond\r\n" +
		"--b--\r\n"
	if model, sure := requestedModel([]byte(form), "multipart/form-data; boundary=b"); !sure ||
		model != "stt-model" {
		t.Fatalf("%q %v", model, sure)
	}
	if model, sure := requestedModel([]byte("--b\r\nnever closes"), "multipart/form-data; "+
		"boundary=b"); !sure || model != "" {
		t.Fatalf("a malformed form names no model: %q %v", model, sure)
	}
	if _, sure := requestedModel([]byte("--b\r\nContent-Disposition: form-data;;\r\n\r\nx\r\n"+
		"--b--"), "multipart/form-data; boundary=b"); sure {
		t.Fatal("a header this reader cannot parse was decided here")
	}
	if model, sure := requestedModel([]byte(`{"model": "m"}`), "application/json"); !sure ||
		model != "m" {
		t.Fatalf("json: %q %v", model, sure)
	}
	if _, sure := requestedModel([]byte(`{"model": 5}`), ""); sure {
		t.Fatal("str() of a number is Python's to write")
	}
}
