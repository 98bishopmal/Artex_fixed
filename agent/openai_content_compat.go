package agent

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"io"
	"net/http"
	"strconv"
	"strings"
)

// openAIMaxBufferedResponseBytes matches Norma's non-streaming response limit
// (64 MiB). The adapter buffers JSON replies to normalize content chunks, so it
// must enforce the same bound before reading the body.
const (
	openAIMaxBufferedResponseBytes int64 = 64 << 20
	openAIMaxSSELineBytes          int64 = 4 << 20
	openAIMaxSSEEventBytes         int64 = 16 << 20
)

// openAIContentCompatTransport normalizes OpenAI-compatible reply content that
// arrives as a list of typed chunks instead of a string. Mistral reasoning
// models do this for both non-streaming `choices[].message.content` and
// streaming `choices[].delta.content`, while Norma decodes both fields as
// strings: non-streaming calls fail to decode and streaming frames carrying an
// array are dropped whole (losing their first text token, tool calls, stop
// reason and usage). Plain string/null content and every non-content field are
// passed through unchanged.
type openAIContentCompatTransport struct {
	base http.RoundTripper
}

func (t openAIContentCompatTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	// Normalize the outgoing request before anything downstream sees it, for
	// Mistral's bundled chat template: it rejects tool-call IDs that are not
	// exactly 9 alphanumeric characters, and it rejects any run of same-role
	// turns after the system message ("roles must alternate"). Either 400s goal
	// decomposition and the agent loop. See rewriteOutgoingRequest.
	if req != nil && req.Method == http.MethodPost && req.Body != nil {
		rewriteOutgoingRequest(req)
	}
	resp, err := t.base.RoundTrip(req)
	// Norma accepts only HTTP 200 for Chat Completions; leave failed responses
	// untouched so its smaller diagnostic read limit still applies.
	if err != nil || resp == nil || resp.Body == nil || resp.StatusCode != http.StatusOK {
		return resp, err
	}
	contentType := strings.ToLower(resp.Header.Get("Content-Type"))
	// Follow the requested streaming mode, not the response media type. A
	// non-streaming request whose response is mislabeled text/event-stream must
	// not enter the SSE line reader, and a requested stream labeled JSON must
	// stay incremental.
	acceptSSE := strings.Contains(strings.ToLower(req.Header.Get("Accept")), "text/event-stream")
	if acceptSSE {
		resp.Body = newOpenAIContentSSEBody(resp.Body)
		resp.ContentLength = -1
		if resp.Header != nil {
			resp.Header.Del("Content-Length")
		}
		return resp, nil
	}
	if contentType != "" && !strings.Contains(contentType, "json") {
		return resp, nil
	}

	// Buffer lazily on the response body, not inside RoundTrip: a body read
	// error must surface to the caller's response reader without looking like a
	// failed connection and causing Norma to retry the completion POST.
	resp.Body = &openAIContentJSONBody{rc: resp.Body, limit: openAIMaxBufferedResponseBytes}
	resp.ContentLength = -1
	if resp.Header != nil {
		resp.Header.Del("Content-Length")
	}
	return resp, nil
}

// rewriteOutgoingRequest normalizes an outgoing OpenAI Chat Completions request
// body so Mistral's bundled chat template accepts it. It shortens tool-call IDs
// to exactly 9 alphanumeric characters (the template raises an exception
// otherwise, but LM Studio and other servers return 32-char IDs that ARTEX
// echoes back verbatim), and it coalesces consecutive same-role turns so the
// conversation strictly alternates user/assistant after the system message (the
// template raises "roles must alternate" otherwise, and ARTEX sends the date
// reminder and the task goal as two separate user turns). Both transforms are
// the most restrictive format every OpenAI-compatible endpoint accepts, so they
// are safe for non-Mistral models too. Best-effort: on any read/parse error the
// body is forwarded unchanged so a malformed or oversized request still reaches
// the provider.
func rewriteOutgoingRequest(req *http.Request) {
	body := req.Body
	if body == nil {
		return
	}
	raw, err := io.ReadAll(io.LimitReader(body, openAIMaxBufferedResponseBytes+1))
	_ = body.Close()
	if err != nil || int64(len(raw)) > openAIMaxBufferedResponseBytes {
		// The original body is already consumed; forward what was read so the
		// request is not silently dropped.
		req.Body = io.NopCloser(bytes.NewReader(raw))
		req.ContentLength = int64(len(raw))
		req.GetBody = func() (io.ReadCloser, error) {
			return io.NopCloser(bytes.NewReader(raw)), nil
		}
		return
	}
	out, changed := normalizeOpenAIRequestMessages(raw)
	if !changed {
		out = raw
	}
	req.Body = io.NopCloser(bytes.NewReader(out))
	req.ContentLength = int64(len(out))
	req.GetBody = func() (io.ReadCloser, error) {
		return io.NopCloser(bytes.NewReader(out)), nil
	}
	if req.Header != nil && req.Header.Get("Content-Length") != "" {
		req.Header.Set("Content-Length", strconv.Itoa(len(out)))
	}
}

// normalizeOpenAIRequestMessages rewrites every assistant tool_calls[].id and
// every tool-result tool_call_id in a Chat Completions request body to its
// 9-char form, then coalesces consecutive same-role plain turns so roles
// alternate. Untouched fields are preserved verbatim as json.RawMessage.
func normalizeOpenAIRequestMessages(raw []byte) ([]byte, bool) {
	var root map[string]json.RawMessage
	if err := json.Unmarshal(raw, &root); err != nil {
		return raw, false
	}
	messagesRaw, ok := root["messages"]
	if !ok {
		return raw, false
	}
	var messages []map[string]json.RawMessage
	if err := json.Unmarshal(messagesRaw, &messages); err != nil {
		return raw, false
	}
	changed := false
	for i := range messages {
		// tool-result message: {"role":"tool","tool_call_id":"..."}
		if idRaw, ok := messages[i]["tool_call_id"]; ok {
			var id string
			if err := json.Unmarshal(idRaw, &id); err == nil {
				if short := shortToolCallID(id); short != id {
					if enc, err := json.Marshal(short); err == nil {
						messages[i]["tool_call_id"] = enc
						changed = true
					}
				}
			}
		}
		// assistant message: {"role":"assistant","tool_calls":[{"id":"..."}]}
		tcRaw, ok := messages[i]["tool_calls"]
		if !ok {
			continue
		}
		var calls []map[string]json.RawMessage
		if err := json.Unmarshal(tcRaw, &calls); err != nil {
			continue
		}
		callsChanged := false
		for j := range calls {
			idRaw, ok := calls[j]["id"]
			if !ok {
				continue
			}
			var id string
			if err := json.Unmarshal(idRaw, &id); err != nil {
				continue
			}
			short := shortToolCallID(id)
			if short == id {
				continue
			}
			if enc, err := json.Marshal(short); err == nil {
				calls[j]["id"] = enc
				callsChanged = true
			}
		}
		if callsChanged {
			if enc, err := json.Marshal(calls); err == nil {
				messages[i]["tool_calls"] = enc
				changed = true
			}
		}
	}
	if merged, didMerge := coalesceAdjacentPlainMessages(messages); didMerge {
		messages = merged
		changed = true
	}
	if !changed {
		return raw, false
	}
	encMessages, err := json.Marshal(messages)
	if err != nil {
		return raw, false
	}
	root["messages"] = encMessages
	out, err := json.Marshal(root)
	if err != nil {
		return raw, false
	}
	return out, true
}

// coalesceAdjacentPlainMessages merges consecutive messages that share a role
// into one, so the sequence strictly alternates user/assistant as Mistral's
// bundled chat template demands ("After the optional system message,
// conversation roles must alternate"). ARTEX sends the date reminder and the
// task goal as two separate user turns, which 400s that template on the very
// first decomposition request. Only plain text turns are eligible: a message
// qualifies when it has exactly a "role" of "user" or "assistant" and a string
// "content", and no other fields — so tool-call turns (tool_calls) and
// tool-result turns (tool_call_id) are never merged and Mistral's native tool
// handling still applies. Merged content is joined with a blank line, which is
// inert for non-Mistral models. Returns the possibly-shortened slice and
// whether any merge happened.
func coalesceAdjacentPlainMessages(messages []map[string]json.RawMessage) ([]map[string]json.RawMessage, bool) {
	// plainRoleContent reports a message's role and string content when it is a
	// mergeable plain turn (exactly role+content, role user/assistant, content a
	// JSON string); ok is false otherwise.
	plainRoleContent := func(m map[string]json.RawMessage) (role, content string, ok bool) {
		if len(m) != 2 {
			return "", "", false
		}
		roleRaw, hasRole := m["role"]
		contentRaw, hasContent := m["content"]
		if !hasRole || !hasContent {
			return "", "", false
		}
		if err := json.Unmarshal(roleRaw, &role); err != nil {
			return "", "", false
		}
		if role != "user" && role != "assistant" {
			return "", "", false
		}
		if err := json.Unmarshal(contentRaw, &content); err != nil {
			return "", "", false
		}
		return role, content, true
	}

	out := make([]map[string]json.RawMessage, 0, len(messages))
	merged := false
	for _, m := range messages {
		if len(out) > 0 {
			prev := out[len(out)-1]
			if prevRole, prevContent, prevOK := plainRoleContent(prev); prevOK {
				if curRole, curContent, curOK := plainRoleContent(m); curOK && curRole == prevRole {
					if enc, err := json.Marshal(prevContent + "\n\n" + curContent); err == nil {
						prev["content"] = enc
						merged = true
						continue
					}
				}
			}
		}
		out = append(out, m)
	}
	if !merged {
		return messages, false
	}
	return out, true
}

// shortToolCallID maps an arbitrary tool-call ID to exactly 9 ASCII
// alphanumerics, deterministically: the same input always yields the same
// output, so a call's id and its result's tool_call_id (built from the same
// original) collapse to the same value. Originals are long random strings, so a
// first-9 slice keeps collisions within a single request negligible; shorter
// inputs are padded from a hash of the original to reach exactly 9.
func shortToolCallID(id string) string {
	var b strings.Builder
	for i := 0; i < len(id); i++ {
		c := id[i]
		if (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') {
			b.WriteByte(c)
		}
	}
	s := b.String()
	if len(s) >= 9 {
		return s[:9]
	}
	h := fnv.New32a()
	_, _ = h.Write([]byte(id))
	pad := strconv.FormatUint(uint64(h.Sum32()), 36)
	for len(s) < 9 {
		s += pad
	}
	return s[:9]
}

// openAIContentJSONBody reads and normalizes a non-streaming JSON response on
// first Read, bounded to limit bytes. Errors are returned from Read, keeping
// them after the transport handoff so Norma does not retry a response it already
// received.
type openAIContentJSONBody struct {
	rc     io.ReadCloser
	limit  int64
	reader io.Reader
	err    error
	loaded bool
}

func (b *openAIContentJSONBody) load() {
	b.loaded = true
	limit := b.limit
	if limit <= 0 {
		limit = openAIMaxBufferedResponseBytes
	}
	raw, err := io.ReadAll(io.LimitReader(b.rc, limit+1))
	if err != nil {
		b.err = err
		return
	}
	if int64(len(raw)) > limit {
		b.err = fmt.Errorf("response body exceeds %d bytes", limit)
		return
	}
	normalized, changed := normalizeOpenAIContentJSON(raw, "message")
	if changed {
		raw = normalized
	}
	b.reader = bytes.NewReader(raw)
}

func (b *openAIContentJSONBody) Read(p []byte) (int, error) {
	if !b.loaded {
		b.load()
	}
	if b.err != nil {
		return 0, b.err
	}
	return b.reader.Read(p)
}

func (b *openAIContentJSONBody) Close() error {
	return b.rc.Close()
}

// normalizeOpenAIContentJSON rewrites `choices[].<container>.content` arrays of
// typed chunks into the concatenated text of their text chunks. container is
// "message" for a complete reply and "delta" for one SSE frame. Other fields
// are kept verbatim as json.RawMessage, so tool calls, finish_reason and usage
// survive a frame that previously failed to decode.
func normalizeOpenAIContentJSON(raw []byte, container string) ([]byte, bool) {
	var root map[string]json.RawMessage
	if err := json.Unmarshal(raw, &root); err != nil {
		return raw, false
	}
	choicesRaw, ok := root["choices"]
	if !ok {
		return raw, false
	}
	var choices []map[string]json.RawMessage
	if err := json.Unmarshal(choicesRaw, &choices); err != nil {
		return raw, false
	}
	changed := false
	for i := range choices {
		containerRaw, ok := choices[i][container]
		if !ok || len(bytes.TrimSpace(containerRaw)) == 0 {
			continue
		}
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(containerRaw, &fields); err != nil {
			continue
		}
		contentRaw, ok := fields["content"]
		if !ok {
			continue
		}
		text, isArray := openAIContentArrayText(contentRaw)
		if !isArray {
			continue
		}
		encodedText, err := json.Marshal(text)
		if err != nil {
			continue
		}
		fields["content"] = encodedText
		encodedFields, err := json.Marshal(fields)
		if err != nil {
			continue
		}
		choices[i][container] = encodedFields
		changed = true
	}
	if !changed {
		return raw, false
	}
	encodedChoices, err := json.Marshal(choices)
	if err != nil {
		return raw, false
	}
	root["choices"] = encodedChoices
	out, err := json.Marshal(root)
	if err != nil {
		return raw, false
	}
	return out, true
}

// openAIContentArrayText reports whether raw is a JSON array of content chunks
// and returns the text of its text chunks. Thinking chunks (whose own text is
// model reasoning, not reply text) and unknown chunk types are ignored. A
// malformed array or text/type field reports false so the original array is
// left for Norma's decoder to reject clearly.
func openAIContentArrayText(raw json.RawMessage) (string, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return "", false
	}
	var chunks []json.RawMessage
	if err := json.Unmarshal(trimmed, &chunks); err != nil {
		return "", false
	}
	var b strings.Builder
	for _, chunkRaw := range chunks {
		chunkTrimmed := bytes.TrimSpace(chunkRaw)
		if len(chunkTrimmed) == 0 {
			continue
		}
		if chunkTrimmed[0] == '"' {
			var s string
			if err := json.Unmarshal(chunkTrimmed, &s); err != nil {
				return "", false
			}
			b.WriteString(s)
			continue
		}
		var chunk map[string]json.RawMessage
		if err := json.Unmarshal(chunkTrimmed, &chunk); err != nil {
			return "", false
		}
		var typ string
		if rawType, ok := chunk["type"]; ok {
			if err := json.Unmarshal(rawType, &typ); err != nil {
				return "", false
			}
		}
		switch strings.ToLower(strings.TrimSpace(typ)) {
		case "thinking", "reasoning", "redacted_thinking":
			continue
		case "", "text", "output_text":
		default:
			continue
		}
		var text string
		if rawText, ok := chunk["text"]; ok {
			if err := json.Unmarshal(rawText, &text); err != nil {
				return "", false
			}
		}
		b.WriteString(text)
	}
	return b.String(), true
}

// transformOpenAISSEDataLines normalizes the data: lines of one SSE event.
// Multiple data lines are joined with '\n' before normalization, matching how
// SSE readers parse them; a changed event becomes one data: line while all
// other fields are emitted separately by the caller.
func transformOpenAISSEDataLines(lines [][]byte) []byte {
	if len(lines) == 0 {
		return nil
	}
	joined := bytes.Join(lines, nil)
	var payloads []string
	var eol []byte
	for _, line := range lines {
		body := bytes.TrimRight(line, "\r\n")
		if !bytes.HasPrefix(body, []byte("data:")) {
			continue
		}
		if eol == nil {
			switch {
			case bytes.HasSuffix(line, []byte("\r\n")):
				eol = []byte("\r\n")
			case bytes.HasSuffix(line, []byte("\n")):
				eol = []byte("\n")
			default:
				eol = []byte("\n")
			}
		}
		value := body[len("data:"):]
		if len(value) > 0 && value[0] == ' ' {
			value = value[1:]
		}
		payloads = append(payloads, string(value))
	}
	if len(payloads) == 0 {
		return joined
	}
	trimmed := bytes.TrimSpace([]byte(strings.Join(payloads, "\n")))
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("[DONE]")) {
		return joined
	}
	normalized, changed := normalizeOpenAIContentJSON(trimmed, "delta")
	if !changed {
		return joined
	}
	out := make([]byte, 0, len("data: ")+len(normalized)+len(eol))
	out = append(out, "data: "...)
	out = append(out, normalized...)
	out = append(out, eol...)
	return out
}

// openAIContentSSEBody transforms SSE events while keeping streaming
// incremental and memory bounded. Non-data lines pass through immediately;
// data lines of the current event are held up to maxEventBytes (each line up
// to maxLineBytes), normalized together at the blank line, and emitted. An
// incomplete final line without a newline is discarded like Norma's SSE
// scanner.
type openAIContentSSEBody struct {
	rc            io.ReadCloser
	br            *bufio.Reader
	pending       []byte
	dataLines     [][]byte
	dataBytes     int64
	maxLineBytes  int64
	maxEventBytes int64
	tailErr       error
}

func newOpenAIContentSSEBody(rc io.ReadCloser) *openAIContentSSEBody {
	return &openAIContentSSEBody{
		rc:            rc,
		br:            bufio.NewReaderSize(rc, 64*1024),
		maxLineBytes:  openAIMaxSSELineBytes,
		maxEventBytes: openAIMaxSSEEventBytes,
	}
}

func (b *openAIContentSSEBody) readLine() ([]byte, error) {
	maxLine := b.maxLineBytes
	if maxLine <= 0 {
		maxLine = openAIMaxSSELineBytes
	}
	var line []byte
	for {
		frag, err := b.br.ReadSlice('\n')
		if len(frag) > 0 {
			if int64(len(line))+int64(len(frag)) > maxLine {
				return nil, fmt.Errorf("SSE line exceeds %d bytes", maxLine)
			}
			line = append(line, frag...)
		}
		if err == bufio.ErrBufferFull {
			continue
		}
		if err != nil {
			if err == io.EOF {
				// Norma's SSE scanner drops a final line without a newline.
				return nil, io.EOF
			}
			return nil, err
		}
		return line, nil
	}
}

func (b *openAIContentSSEBody) flushDataLines() []byte {
	if len(b.dataLines) == 0 {
		return nil
	}
	out := transformOpenAISSEDataLines(b.dataLines)
	b.dataLines = nil
	b.dataBytes = 0
	return out
}

func (b *openAIContentSSEBody) Read(p []byte) (int, error) {
	for len(b.pending) == 0 {
		if b.tailErr != nil {
			return 0, b.tailErr
		}
		line, err := b.readLine()
		if err != nil {
			if err == io.EOF {
				if flushed := b.flushDataLines(); len(flushed) > 0 {
					b.pending = flushed
					b.tailErr = io.EOF
					break
				}
				return 0, io.EOF
			}
			return 0, err
		}
		if len(bytes.TrimRight(line, "\r\n")) == 0 {
			b.pending = append(b.flushDataLines(), line...)
			break
		}
		if bytes.HasPrefix(line, []byte("data:")) {
			maxEvent := b.maxEventBytes
			if maxEvent <= 0 {
				maxEvent = openAIMaxSSEEventBytes
			}
			if b.dataBytes+int64(len(line)) > maxEvent {
				return 0, fmt.Errorf("SSE event exceeds %d bytes", maxEvent)
			}
			b.dataLines = append(b.dataLines, line)
			b.dataBytes += int64(len(line))
			continue
		}
		// Other fields and comments are ignored by the SSE consumer, so pass
		// them through without retaining them in the event buffer.
		b.pending = line
	}
	n := copy(p, b.pending)
	b.pending = b.pending[n:]
	return n, nil
}

func (b *openAIContentSSEBody) Close() error {
	return b.rc.Close()
}
