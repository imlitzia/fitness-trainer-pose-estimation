// Links the EMG monitor (the /emg page in the Muscle tab) with the workout page:
// tabs, live muscle strip, and recording EMG alongside each workout.
document.addEventListener('DOMContentLoaded', function() {
    const frame = document.getElementById('emg-frame');
    const tabs = {
        workout: { button: document.getElementById('tab-workout'), view: document.getElementById('view-workout') },
        emg: { button: document.getElementById('tab-emg'), view: document.getElementById('view-emg') }
    };
    const valueText = document.getElementById('emg-value');
    const stateText = document.getElementById('emg-state');
    const savedText = document.getElementById('emg-saved');
    const openBtn = document.getElementById('emg-open');
    const autoRecord = document.getElementById('emg-auto-record');
    const trace = document.getElementById('emg-trace');

    const TRACE_MS = 8000;

    // Null until the EMG page has loaded
    const emg = () => frame.contentWindow && frame.contentWindow.EMG;

    // ==================== Tabs ====================
    function showTab(name) {
        Object.entries(tabs).forEach(([key, tab]) => {
            const active = key === name;
            tab.view.hidden = !active;
            tab.button.classList.toggle('active', active);
            tab.button.setAttribute('aria-selected', String(active));
        });
        history.replaceState(null, '', name === 'emg' ? '#emg' : location.pathname);
    }
    tabs.workout.button.addEventListener('click', () => showTab('workout'));
    tabs.emg.button.addEventListener('click', () => showTab('emg'));
    openBtn.addEventListener('click', () => showTab('emg'));
    if (location.hash === '#emg') showTab('emg');

    // ==================== Live strip ====================
    autoRecord.checked = localStorage.getItem('emgAutoRecord') !== 'false'; // default ON
    autoRecord.addEventListener('change', () => localStorage.setItem('emgAutoRecord', String(autoRecord.checked)));

    function updateStrip() {
        const link = emg();
        const s = link ? link.state() : { connected: false };
        const readable = s.connected && s.live;

        valueText.textContent = !readable ? '--' : s.pct !== null ? `${Math.max(0, Math.round(s.pct))}% MVC` : Math.round(s.env);
        valueText.classList.toggle('contracting', Boolean(readable && s.active));
        stateText.textContent = !s.connected ? 'Sensor not connected'
            : !s.live ? 'No signal - check the sensor'
            : (s.recording ? '● Recording · ' : '') + (s.sim ? 'Simulated · ' : '')
                + (!s.calibrated ? 'Not calibrated' : s.active ? 'Contracting' : 'Relaxed');
        openBtn.textContent = s.connected ? 'Open EMG' : 'Set up sensor';
        if (!tabs.workout.view.hidden) drawTrace(readable ? link.recent(TRACE_MS, 300) : []);
    }

    function drawTrace(values) {
        const dpr = window.devicePixelRatio || 1;
        const w = trace.clientWidth, h = trace.clientHeight;
        trace.width = Math.round(w * dpr);
        trace.height = Math.round(h * dpr);
        const ctx = trace.getContext('2d');
        ctx.scale(dpr, dpr);
        const top = Math.max(100, ...values.filter(v => v !== null)) * 1.1;
        ctx.strokeStyle = '#3498db';
        ctx.lineWidth = 2;
        ctx.beginPath();
        values.forEach((v, i) => {
            if (v !== null) ctx.lineTo(i / (values.length - 1) * w, h - 2 - v / top * (h - 4));
        });
        ctx.stroke();
    }
    setInterval(updateStrip, 100);

    // ==================== Recording with the workout ====================
    function showSaved(text, isError) {
        savedText.textContent = text;
        savedText.classList.toggle('active', !isError);
        savedText.classList.toggle('error-text', Boolean(isError));
    }

    document.addEventListener('workout:start', event => {
        showSaved('');
        if (!autoRecord.checked) return;
        const link = emg();
        const side = { left: 'L', right: 'R' }[event.detail.side];
        const started = link && link.state().live && link.startWorkout({
            exercise: event.detail.exercise,
            set_number: 'all', // the camera's set numbers are in the event column
            ...(side && { side })
        });
        if (!started) {
            showSaved('EMG is not being recorded for this workout: the sensor is not streaming, or the EMG tab is busy.', true);
            return;
        }
        link.onWorkoutTrial = saveTrial;
    });

    document.addEventListener('workout:stop', () => {
        const link = emg();
        if (link) link.stopWorkout();
    });

    // Runs when a workout recording ends, also if the sensor was unplugged part-way
    async function saveTrial(trial) {
        const link = emg();
        try {
            link.addPoseReps(trial, await (await fetch('/rep_events')).json());
            const response = await fetch('/save_emg', {
                method: 'POST',
                headers: { 'Content-Type': 'text/csv' },
                body: link.csv(trial)
            });
            const result = await response.json();
            if (result.success) showSaved(`EMG saved to: ${result.file}`);
            else if (response.status === 409) showSaved('EMG kept in the EMG tab only, because CSV recording is off.');
            else throw new Error(result.error);
        } catch (error) {
            console.error('Error saving EMG:', error);
            showSaved(`Could not save the EMG file (${error.message}). The recording is still in the EMG tab: export it there.`, true);
        }
    }
});
