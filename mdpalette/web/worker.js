'use strict';

// Same messages as the worker of the original web app, but the work is done by
// the local Python server.  Request: one JSON line, then the RGBA pixels.
// Response: one JSON message per line.

function toBytes(base64) {
    const s = atob(base64);
    const out = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out;
}

function deliver(line) {
    const { binary, ...msg } = JSON.parse(line);
    for (const [name, data] of Object.entries(binary || {})) msg[name] = toBytes(data);
    postMessage(msg);
}

onmessage = async e => {
    const { inputData, ...job } = e.data;
    try {
        const res = await fetch('process', { method: 'POST', body: new Blob([JSON.stringify(job), '\n', inputData]) });
        if (!res.ok) throw new Error(`server answered ${res.status}`);
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let text = '';
        for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            const lines = (text + decoder.decode(value, { stream: true })).split('\n');
            text = lines.pop();
            lines.forEach(deliver);
        }
    } catch (err) {
        postMessage({ type: 'error', message: err.message });
    }
};
