// Voice Setup page: the human (cloned) and AI voice conditions.
document.addEventListener('DOMContentLoaded', function() {
    const $ = id => document.getElementById(id);
    const SAMPLE_RATE = 22050;      // what the recording is saved at (XTTS resamples internally)
    const MAX_RECORD_SEC = 60;

    let state = null;
    let pollTimer = null;
    let take = null;                // { wav: Blob, seconds: number }
    let recorder = null;
    const player = new Audio();

    // ==================== Helpers ====================
    function el(tag, props = {}, children = []) {
        const node = document.createElement(tag);
        Object.entries(props).forEach(([k, v]) => {
            if (k === 'class') node.className = v;
            else if (k === 'text') node.textContent = v;
            else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
            else if (v !== undefined && v !== null && v !== false) node.setAttribute(k, v === true ? '' : v);
        });
        children.forEach(c => c && node.appendChild(typeof c === 'string' ? document.createTextNode(c) : c));
        return node;
    }

    async function api(url, options = {}) {
        const response = await fetch(url, options);
        const data = await response.json().catch(() => ({ success: false, error: `HTTP ${response.status}` }));
        if (!data.success) throw new Error(data.error || `HTTP ${response.status}`);
        return data;
    }

    function postJSON(url, body) {
        return api(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    }

    function setStatus(text, isError) {
        $('record-status').textContent = text;
        $('record-status').classList.toggle('error-text', Boolean(isError));
        $('record-status').classList.toggle('active', Boolean(text) && !isError);
    }

    function play(url) {
        player.pause();
        player.src = url;
        player.play().catch(error => alert('Could not play the clip: ' + error.message));
    }

    const fmtTime = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

    // ==================== State ====================
    async function refresh() {
        try {
            state = await api('/api/voice/state');
        } catch (error) {
            console.error('Error loading voice state:', error);
            return;
        }
        render();
        const busy = state.ai.job.state === 'running' || state.profiles.some(p => p.job.state === 'running');
        clearTimeout(pollTimer);
        if (busy) pollTimer = setTimeout(refresh, 2000);
    }

    function render() {
        $('xtts-warning').hidden = state.xtts_installed;
        renderCondition();
        renderProfiles();
        renderAi();
        renderScript();
    }

    // ==================== 1. Condition ====================
    function renderCondition() {
        document.querySelectorAll('input[name="condition"]').forEach(radio => {
            radio.checked = radio.value === state.settings.condition;
        });
        const active = state.profiles.find(p => p.id === state.settings.active_profile);
        const human = document.querySelector('.condition-state[data-for="human"]');
        const ai = document.querySelector('.condition-state[data-for="ai"]');
        const describe = (node, label, clips) => {
            node.textContent = clips.complete ? `${label}: all ${clips.total} lines ready`
                : `${label}: ${clips.ready}/${clips.total} lines generated`;
            node.className = 'condition-state ' + (clips.complete ? 'ok-text' : 'warn-text');
        };
        if (active) describe(human, active.name, active.clips);
        else { human.textContent = 'No recorded voice selected yet'; human.className = 'condition-state warn-text'; }
        describe(ai, state.ai.speaker, state.ai.clips);
    }

    document.querySelectorAll('input[name="condition"]').forEach(radio => radio.addEventListener('change', async () => {
        try {
            await postJSON('/api/voice/settings', { condition: radio.value });
        } catch (error) {
            alert('Could not change the condition: ' + error.message);
        }
        refresh();
    }));

    // ==================== 2. Record ====================
    $('record-btn').addEventListener('click', () => (recorder ? stopRecording() : startRecording()));

    // Copies the microphone's raw samples to the page. Recording PCM directly (instead of
    // MediaRecorder's compressed webm/ogg) means nothing has to be decoded afterwards, so it
    // can't fail with "Unable to decode audio data".
    const CAPTURE_WORKLET = `
        class Capture extends AudioWorkletProcessor {
            process(inputs) {
                const ch = inputs[0] && inputs[0][0];
                if (ch) this.port.postMessage(ch.slice(0));
                return true;
            }
        }
        registerProcessor('capture', Capture);`;

    async function startRecording() {
        let stream;
        try {
            stream = await navigator.mediaDevices.getUserMedia({
                audio: { echoCancellation: false, noiseSuppression: true, autoGainControl: false, channelCount: 1 }
            });
        } catch (error) {
            setStatus('Could not open the microphone: ' + error.message, true);
            return;
        }
        discardTake();
        const ctx = new AudioContext();
        const chunks = [];
        let node;
        try {
            const moduleUrl = URL.createObjectURL(new Blob([CAPTURE_WORKLET], { type: 'text/javascript' }));
            await ctx.audioWorklet.addModule(moduleUrl);
            URL.revokeObjectURL(moduleUrl);
            node = new AudioWorkletNode(ctx, 'capture');
        } catch (error) {
            stream.getTracks().forEach(t => t.stop());
            ctx.close();
            setStatus('This browser cannot record here (' + error.message + '). Use Chrome or Edge, or upload a file.', true);
            return;
        }
        node.port.onmessage = e => chunks.push(e.data);
        const source = ctx.createMediaStreamSource(stream);
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 1024;
        const mute = ctx.createGain();
        mute.gain.value = 0;   // the graph must reach the speakers to run, but stay silent
        source.connect(analyser);
        source.connect(node);
        node.connect(mute).connect(ctx.destination);
        if (ctx.state === 'suspended') await ctx.resume();

        recorder = { stream, ctx, node, chunks, analyser, started: performance.now(), raf: 0 };
        $('record-btn').textContent = '⏹ Stop recording';
        $('record-btn').classList.add('recording');
        setStatus('Recording... read the passage aloud.');
        drawMeter();
    }

    function drawMeter() {
        if (!recorder) return;
        const { analyser, started } = recorder;
        const data = new Float32Array(analyser.fftSize);
        analyser.getFloatTimeDomainData(data);
        const peak = data.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
        const canvas = $('level-meter'), g = canvas.getContext('2d');
        g.clearRect(0, 0, canvas.width, canvas.height);
        g.fillStyle = peak > 0.95 ? '#e74c3c' : peak > 0.1 ? '#27ae60' : '#f1c40f';
        g.fillRect(0, 0, Math.min(1, peak) * canvas.width, canvas.height);
        const elapsed = (performance.now() - started) / 1000;
        $('record-timer').textContent = fmtTime(elapsed);
        if (elapsed >= MAX_RECORD_SEC) { stopRecording(); return; }
        recorder.raf = requestAnimationFrame(drawMeter);
    }

    async function stopRecording() {
        if (!recorder) return;
        const { stream, ctx, node, chunks, raf } = recorder;
        recorder = null;
        cancelAnimationFrame(raf);
        node.port.onmessage = null;
        stream.getTracks().forEach(t => t.stop());
        $('record-btn').textContent = '⏺ Record again';
        $('record-btn').classList.remove('recording');
        const canvas = $('level-meter');
        canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);

        const total = chunks.reduce((n, c) => n + c.length, 0);
        if (!total) {
            ctx.close();
            setStatus('No sound was captured. Check that the right microphone is selected (padlock icon in the address bar, or Windows sound settings) and try again.', true);
            return;
        }
        const buffer = ctx.createBuffer(1, total, ctx.sampleRate);
        const out = buffer.getChannelData(0);
        let offset = 0;
        chunks.forEach(c => { out.set(c, offset); offset += c.length; });
        ctx.close();
        await useBuffer(buffer);
    }

    $('upload-input').addEventListener('change', async e => {
        const file = e.target.files[0];
        e.target.value = '';
        if (!file) return;
        setStatus('Processing the file...');
        let decoded;
        try {
            const decodeCtx = new AudioContext();
            decoded = await decodeCtx.decodeAudioData(await file.arrayBuffer());
            decodeCtx.close();
        } catch (error) {
            console.error('Could not decode', file.name, file.type, error);
            setStatus(`The browser cannot read "${file.name}". Convert it to WAV or MP3 and try again, or record here instead.`, true);
            return;
        }
        await useBuffer(decoded);
    });

    // Recording or upload -> trimmed mono 16-bit WAV at SAMPLE_RATE, so the server never needs ffmpeg
    async function useBuffer(audioBuffer) {
        setStatus('Processing the recording...');
        try {
            const frames = Math.ceil(audioBuffer.duration * SAMPLE_RATE);
            const offline = new OfflineAudioContext(1, frames, SAMPLE_RATE);
            const source = offline.createBufferSource();
            source.buffer = audioBuffer;  // resampled, and multi-channel mixed down to mono
            source.connect(offline.destination);
            source.start();
            const samples = trimSilence((await offline.startRendering()).getChannelData(0));
            const seconds = samples.length / SAMPLE_RATE;
            const peak = samples.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
            if (peak < 0.003) {
                setStatus('The recording is silent. Check that the right microphone is selected and not muted, then record again.', true);
                return;
            }
            take = { wav: encodeWav(samples, SAMPLE_RATE), seconds };
            $('take-audio').src = URL.createObjectURL(take.wav);
            $('take').hidden = false;
            const notes = [];
            if (seconds < state.min_sample_sec) notes.push(`too short, need at least ${state.min_sample_sec}s`);
            else if (seconds < 12) notes.push('15-30 s gives a closer clone');
            if (peak < 0.05) notes.push('very quiet, move closer to the microphone');
            if (peak > 0.99) notes.push('clipping, move a little further away');
            $('take-info').textContent = `${seconds.toFixed(1)} s` + (notes.length ? ` - ${notes.join('; ')}` : '');
            setStatus('Listen back, then save.');
        } catch (error) {
            console.error(error);
            setStatus('Could not process the recording: ' + error.message, true);
        }
    }

    function trimSilence(samples) {
        const threshold = 0.01, pad = Math.round(0.2 * SAMPLE_RATE);
        let start = 0, end = samples.length - 1;
        while (start < end && Math.abs(samples[start]) < threshold) start++;
        while (end > start && Math.abs(samples[end]) < threshold) end--;
        return samples.slice(Math.max(0, start - pad), Math.min(samples.length, end + pad));
    }

    function encodeWav(samples, rate) {
        const buffer = new ArrayBuffer(44 + samples.length * 2);
        const view = new DataView(buffer);
        const str = (offset, s) => [...s].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
        str(0, 'RIFF'); view.setUint32(4, 36 + samples.length * 2, true); str(8, 'WAVE');
        str(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
        view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true);
        view.setUint16(34, 16, true); str(36, 'data'); view.setUint32(40, samples.length * 2, true);
        samples.forEach((v, i) => view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, v)) * 0x7fff, true));
        return new Blob([buffer], { type: 'audio/wav' });
    }

    function discardTake() {
        take = null;
        $('take').hidden = true;
        $('take-audio').removeAttribute('src');
    }
    $('discard-btn').addEventListener('click', () => { discardTake(); setStatus(''); });

    $('save-btn').addEventListener('click', async () => {
        if (!take) return;
        const name = $('person-name').value.trim();
        if (!name) { setStatus("Enter the person's name.", true); $('person-name').focus(); return; }
        if (!$('consent').checked) { setStatus('Confirm the person has agreed to have their voice cloned.', true); return; }
        const form = new FormData();
        form.append('name', name);
        form.append('relationship', $('person-relationship').value.trim());
        form.append('consent', 'true');
        form.append('audio', take.wav, 'sample.wav');
        $('save-btn').disabled = true;
        try {
            const data = await api('/api/voice/profiles', { method: 'POST', body: form });
            discardTake();
            $('person-name').value = '';
            $('person-relationship').value = '';
            $('consent').checked = false;
            $('record-btn').textContent = '⏺ Start recording';
            $('record-timer').textContent = '0:00';
            setStatus(`Saved ${data.profile.name}'s voice. Now generate their clips below.`);
            refresh();
        } catch (error) {
            setStatus('Could not save: ' + error.message, true);
        } finally {
            $('save-btn').disabled = false;
        }
    });

    // ==================== 3. Profiles ====================
    function clipsRow(target, clips, job) {
        const running = job.state === 'running';
        const children = [];
        if (running) {
            const pct = job.total ? Math.round(100 * (job.done || 0) / job.total) : 0;
            const bar = el('span'); bar.style.width = pct + '%';
            children.push(el('div', { class: 'progress', role: 'progressbar', 'aria-valuenow': pct, 'aria-valuemin': 0, 'aria-valuemax': 100 }, [bar]));
            children.push(el('span', { text: `${job.done || 0}/${job.total} · ${job.message || ''}` }));
        } else {
            children.push(el('span', {
                class: clips.complete ? 'ok-text' : 'warn-text',
                text: clips.complete ? `✓ All ${clips.total} clips ready` : `${clips.ready}/${clips.total} clips generated`
            }));
            if (job.state === 'error') children.push(el('span', { class: 'warn-text', text: `Last run failed: ${job.error}` }));
            children.push(el('button', {
                class: 'btn primary-btn', type: 'button', disabled: !state.xtts_installed,
                text: clips.ready ? '↻ Regenerate clips' : '⚙ Generate clips',
                onclick: () => generate(target)
            }));
        }
        return el('div', { class: 'voice-clips' }, children);
    }

    async function generate(target) {
        try {
            await api(`/api/voice/generate/${target}`, { method: 'POST' });
        } catch (error) {
            alert('Could not start generating: ' + error.message);
        }
        refresh();
    }

    function renderProfiles() {
        const list = $('profile-list');
        list.replaceChildren();
        if (!state.profiles.length) {
            list.appendChild(el('p', { class: 'empty-note', text: 'No voices recorded yet.' }));
            return;
        }
        state.profiles.forEach(p => {
            const active = p.id === state.settings.active_profile;
            list.appendChild(el('div', { class: 'profile' + (active ? ' active' : '') }, [
                el('input', {
                    type: 'radio', name: 'active-profile', checked: active, 'aria-label': `Use ${p.name}'s voice`,
                    onchange: async () => {
                        try { await postJSON('/api/voice/settings', { active_profile: p.id }); }
                        catch (error) { alert(error.message); }
                        refresh();
                    }
                }),
                el('div', {}, [
                    el('div', { class: 'profile-name', text: p.name + (active ? '  (used for the human condition)' : '') }),
                    el('div', { class: 'profile-meta', text: [p.relationship, `${p.sample_sec}s recording`, `consent ${p.consent_at.replace('T', ' ')}`].filter(Boolean).join(' · ') })
                ]),
                el('div', { class: 'profile-actions' }, [
                    el('button', { class: 'btn secondary-btn', type: 'button', text: '▶ Recording', onclick: () => play(`/api/voice/sample/${p.id}?t=${Date.now()}`) }),
                    el('button', {
                        class: 'btn secondary-btn', type: 'button', text: '🗑 Delete',
                        onclick: async () => {
                            if (!confirm(`Delete ${p.name}'s recording and every clip made from it? This can't be undone.`)) return;
                            try { await api(`/api/voice/profiles/${p.id}`, { method: 'DELETE' }); }
                            catch (error) { alert('Could not delete: ' + error.message); }
                            refresh();
                        }
                    })
                ]),
                clipsRow(p.id, p.clips, p.job)
            ]));
        });
    }

    // ==================== 4. AI voice ====================
    function renderAi() {
        const select = $('ai-speaker');
        if (!select.options.length) {
            Object.entries(state.ai.speakers).forEach(([group, names]) => {
                const optgroup = el('optgroup', { label: group[0].toUpperCase() + group.slice(1) });
                names.forEach(n => optgroup.appendChild(el('option', { value: n, text: n })));
                select.appendChild(optgroup);
            });
        }
        if (![...select.options].some(o => o.value === state.ai.speaker)) {
            select.appendChild(el('option', { value: state.ai.speaker, text: state.ai.speaker }));
        }
        select.value = state.ai.speaker;
        select.disabled = state.ai.job.state === 'running';
        $('ai-clips').replaceWith(Object.assign(clipsRow('_ai', state.ai.clips, state.ai.job), { id: 'ai-clips' }));
    }

    $('ai-speaker').addEventListener('change', async e => {
        if (state.ai.clips.ready && !confirm('Changing the speaker deletes the current AI clips. Continue?')) {
            e.target.value = state.ai.speaker;
            return;
        }
        try { await postJSON('/api/voice/settings', { ai_speaker: e.target.value }); }
        catch (error) { alert(error.message); }
        refresh();
    });

    // ==================== 5. Script ====================
    function renderScript() {
        const body = $('script-body');
        body.replaceChildren();
        const active = state.profiles.find(p => p.id === state.settings.active_profile);
        const playCell = (target, readyIds, id, label) => el('td', {}, [el('button', {
            class: 'play-btn', type: 'button', text: '▶', 'aria-label': label,
            disabled: !target || !readyIds.includes(id),
            title: !target ? 'No recorded voice selected' : readyIds.includes(id) ? label : 'Not generated yet',
            onclick: () => play(`/api/voice/clip/${target}/${id}?t=${Date.now()}`)
        })]);
        Object.entries(state.script.states).forEach(([name, spec]) => {
            (spec.lines || []).forEach((line, i) => {
                body.appendChild(el('tr', {}, [
                    el('td', { class: 'state-name' }, i === 0 ? [name.replace(/_/g, ' '), el('span', { class: 'state-desc', text: spec.description || '' })] : []),
                    el('td', { text: `“${line.text}”` }),
                    playCell(active && active.id, active ? active.clips.ready_ids : [], line.id, `Play "${line.text}" in the human voice`),
                    playCell('_ai', state.ai.clips.ready_ids, line.id, `Play "${line.text}" in the AI voice`)
                ]));
            });
        });
    }

    refresh();
});
