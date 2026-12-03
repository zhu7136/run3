"""Credential-free, bounded result transfer over the platform's complete task log."""
import base64
import hashlib
import json

MAX_BYTES = 8 * 1024 * 1024


def emit_archive(data, emit=print):
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError('Evaluation archive exceeds8MiB transfer limit')
    chunks = [data[i:i+3072] for i in range(0, len(data), 3072)]
    meta = {'bytes': len(data), 'chunks': len(chunks), 'sha256': hashlib.sha256(data).hexdigest()}
    emit('EVAL_ARCHIVE_BEGIN '+json.dumps(meta), flush=True)
    for i, chunk in enumerate(chunks):
        emit('EVAL_ARCHIVE_CHUNK '+json.dumps({'i': i, 'b64': base64.b64encode(chunk).decode()}), flush=True)
    emit('EVAL_ARCHIVE_END '+json.dumps(meta), flush=True)


def decode_archive(text):
    begin = end = None
    chunks = {}
    for line in text.splitlines():
        for marker in ['EVAL_ARCHIVE_BEGIN ', 'EVAL_ARCHIVE_CHUNK ', 'EVAL_ARCHIVE_END ']:
            if marker not in line:
                continue
            value = json.JSONDecoder().raw_decode(line.split(marker, 1)[1])[0]
            if marker == 'EVAL_ARCHIVE_BEGIN ':
                if begin is not None:
                    raise ValueError('Multiple archives in one task log')
                begin = value
                if not 0 < begin['bytes'] <= MAX_BYTES or not 0 < begin['chunks'] <= 3000:
                    raise ValueError('Invalid archive bounds')
            elif marker == 'EVAL_ARCHIVE_END ':
                end = value
            else:
                i = value['i']
                if i in chunks:
                    raise ValueError('Duplicate chunk')
                chunks[i] = base64.b64decode(value['b64'], validate=True)
    if begin is None or begin != end or set(chunks) != set(range(begin['chunks'])):
        raise ValueError('Incomplete archive; refuse to report complete results')
    data = b''.join(chunks[i] for i in range(begin['chunks']))
    if len(data) != begin['bytes'] or hashlib.sha256(data).hexdigest() != begin['sha256']:
        raise ValueError('Archive digest mismatch')
    return data, begin