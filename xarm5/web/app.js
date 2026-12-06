// The pendant's behaviour. State arrives over a WebSocket twenty times a
// second; every button is one POST. The page never decides what the arm may
// do. The driver does, and its refusals are shown word for word.
//
// Safety rules kept here:
//   * dragging a slider only moves the orange preview; the arm moves on a press
//   * anything that moves the arm is locked unless the arm reports ready
//   * Space and Esc always send STOP, wherever the focus is

import { createArmView } from '/static/scene.js';

const JOINT_ROLES = ['base turn', 'shoulder', 'elbow', 'wrist tilt', 'wrist turn'];
const MODE_NAMES = {
  0: 'Position', 1: 'Servo', 2: 'Manual', 4: 'Joint velocity',
  5: 'Line velocity', 6: 'Joint planning', 7: 'Line planning',
};
const ARRIVED_DEG = 0.06;

const $ = (id) => document.getElementById(id);

const ui = {
  model: null,
  view: null,            // 3D handles; stays null if the browser has no WebGL
  cad: '',               // label for the 3D model's source
  state: null,           // newest state from the arm
  online: false,         // the panel program on this computer is answering
  lastFrame: 0,
  poseKey: '',           // which arm the 3D pose belongs to
  targets: null,         // joint angles being previewed, or null to follow the arm
  heading: null,         // the preview the arm was sent to with Move to target, while it stands
  holding: new Set(),    // sliders the person is dragging right now
  steps: { joint: 5, linear: 10, yaw: 5 },
  mode: 'joints',        // which half of the Move panel is showing
  ipTouched: false,
  rows: [],
  painting: false,
};

// ------------------------------------------------------------------ helpers

function put(element, text) {
  if (element.textContent !== text) element.textContent = text;
}

function flag(element, name, on) {
  if (element[name] !== on) element[name] = on;
}

function data(element, name, value) {
  if (element.dataset[name] !== value) element.dataset[name] = value;
}

function number(value, digits = 1) {
  if (!Number.isFinite(value)) return '—';
  const scale = 10 ** digits;
  return ((Math.round(value * scale) / scale) + 0).toFixed(digits);
}

function toast(text, kind = 'info') {
  const list = $('toasts');
  for (const old of [...list.children]) {
    if (old.dataset.text === text) old.remove();
  }
  const item = document.createElement('li');
  item.className = 'toast';
  item.dataset.kind = kind;
  item.dataset.text = text;
  const stamp = document.createElement('time');
  stamp.textContent = new Date().toLocaleTimeString([], { hour12: false });
  item.append(stamp, document.createTextNode(text));
  const leave = () => {
    item.classList.add('is-leaving');
    setTimeout(() => item.remove(), 260);
  };
  item.addEventListener('click', leave);
  setTimeout(leave, kind === 'error' ? 10000 : 3500);
  list.append(item);
  while (list.children.length > 3) list.firstElementChild.remove();
}

// --------------------------------------------------------- talking to the arm

async function post(path, body = {}) {
  let response;
  try {
    response = await fetch(`/api/${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
  } catch {
    toast('The panel program on this computer is not answering, so nothing was sent to the arm.', 'error');
    return { ok: false };
  }
  let reply;
  try {
    reply = await response.json();
  } catch {
    reply = { ok: false, error: `The panel program answered with an error (${response.status}).` };
  }
  if (reply.state) accept(reply.state);
  if (!reply.ok) toast(reply.error || 'That did not work.', 'error');
  return reply;
}

/** One press, one request: the key shows it is working and ignores repeats. */
async function press(button, path, body) {
  if (button.classList.contains('is-busy')) return { ok: false };
  button.classList.add('is-busy');
  try {
    return await post(path, body);
  } finally {
    button.classList.remove('is-busy');
  }
}

function accept(state) {
  ui.state = state;
  ui.lastFrame = performance.now();
  if (ui.view) pose3d(state);
  schedulePaint();
}

function pose3d(state) {
  const key = `${state.connected}|${state.simulated}|${state.ip}`;
  ui.view.setJoints(state.joints, key !== ui.poseKey);
  ui.poseKey = key;
  ui.view.setTcpOffset(state.tcp_offset);
  const position = state.gripper.position;
  ui.view.setGripper(position === 'open' ? 1 : position === 'closed' ? 0 : null);
}

function listen() {
  const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
  const socket = new WebSocket(`${scheme}://${location.host}/ws`);
  socket.addEventListener('message', (event) => {
    ui.online = true;
    accept(JSON.parse(event.data));
  });
  socket.addEventListener('close', () => {
    ui.online = false;
    schedulePaint();
    setTimeout(listen, 1000);
  });
  socket.addEventListener('error', () => socket.close());
}

/** What state the whole rig is in, in the order that matters to someone standing at it. */
function situation() {
  const s = ui.state;
  if (!ui.online || !s) {
    return { link: 'offline', lamp: 'off', text: 'Panel offline', why: 'The panel program on this computer is not running.' };
  }
  if (!s.connected) {
    return { link: 'none', lamp: 'off', text: 'Not connected', why: 'Not connected to an arm.' };
  }
  if (!s.responding) {
    return { link: 'lost', lamp: 'fault', text: 'Not responding', why: 'The arm has stopped answering.' };
  }
  if (s.error_code) {
    return { link: 'live', lamp: 'fault', text: `Error ${s.error_code}`, why: 'The arm has an error. Fix the cause, then press Clear error.' };
  }
  if (!s.enabled) {
    return { link: 'live', lamp: 'idle', text: 'Motors off', why: 'The motors are off. Press Enable to power them.' };
  }
  if (s.mode !== 0) {
    const mode = (MODE_NAMES[s.mode] || `mode ${s.mode}`).toLowerCase();
    return { link: 'live', lamp: 'idle', text: `${mode} mode`, why: `The arm is in ${mode} mode. Press Enable to put it back in position control.` };
  }
  if (s.moving) return { link: 'live', lamp: 'moving', text: 'Moving', why: '' };
  if (s.ready) return { link: 'live', lamp: 'ready', text: 'Ready', why: '' };
  return { link: 'live', lamp: 'idle', text: s.state_text, why: `The arm is ${s.state_text}. Press Enable to make it ready again.` };
}

/** True only when a motion command would be accepted and nothing is in flight. */
function free() {
  const s = ui.state;
  return Boolean(ui.online && s && s.connected && s.responding && s.ready && !s.moving);
}

// ---------------------------------------------------------------- painting

function schedulePaint() {
  if (ui.painting) return;
  ui.painting = true;
  requestAnimationFrame(() => {
    ui.painting = false;
    paint();
  });
}

function paint() {
  const s = ui.state;
  const sit = situation();
  const live = sit.link === 'live';
  const ready = live && s.ready;
  const body = document.body;

  data(body, 'link', sit.link);
  data(body, 'lamp', sit.lamp);
  data(body, 'sim', String(live && s.simulated));
  const posed = !live || s.pose_known !== false;
  data(body, 'pose', posed ? 'known' : 'unknown');
  flag($('pose-note'), 'hidden', posed);
  put($('status-text'), sit.text);

  paintLink(s, sit);
  paintAlarm(s, sit);
  paintPower(s, sit, live, ready);
  paintSpeed(s, live);
  paintJoints(s, ready);
  paintLineJog(s, live, ready);
  paintGripper(s, live);
  paintReadout(s, live);
}

function paintLink(s, sit) {
  const connected = sit.link === 'live' || sit.link === 'lost';
  const offline = sit.link === 'offline';
  const ip = $('ip');
  flag($('btn-connect'), 'hidden', connected);
  flag($('btn-sim'), 'hidden', connected);
  flag($('btn-disconnect'), 'hidden', !connected);
  flag($('btn-connect'), 'disabled', offline);
  flag($('btn-sim'), 'disabled', offline);
  flag(ip, 'readOnly', connected);
  flag(ip, 'disabled', offline);
  if (connected) {
    const shown = s.simulated ? 'simulated' : (s.ip || '');
    if (ip.value !== shown) ip.value = shown;
    ui.ipTouched = false;
  } else if (!ui.ipTouched && document.activeElement !== ip) {
    const wanted = (s && !s.simulated && s.ip) || (ui.model && ui.model.default_ip) || '';
    if (ip.value !== wanted) ip.value = wanted;
  }
  put($('status-sub'), connected ? (s.simulated ? 'simulated arm' : (s.ip || '')) : '');
  put($('tag-mode'), {
    offline: 'Panel offline',
    none: 'No arm',
    lost: 'No signal',
    live: s && s.simulated ? 'Simulated arm' : 'Live arm',
  }[sit.link]);
  const firmware = sit.link === 'live' && !s.simulated && s.version ? ` · firmware ${s.version.replace(/^v/, '')}` : '';
  put($('tag-detail'), ui.cad + firmware);
}

function paintAlarm(s, sit) {
  const alarm = $('alarm');
  let show = null;
  if (sit.link === 'offline') {
    show = {
      kind: 'error', clear: false, title: 'Panel offline',
      text: 'This page has lost the panel program on this computer, so STOP here cannot reach the arm. '
        + 'Use the red button on the arm’s control box. The page reconnects by itself once the program is running again.',
    };
  } else if (sit.link === 'lost') {
    show = {
      kind: 'error', clear: false, title: 'Arm not responding',
      text: 'No reports from the arm for two seconds, so STOP here may not reach it. '
        + 'Use the red button on the control box, then check the arm’s power and the network cable.',
    };
  } else if (sit.link === 'live' && s.error_code) {
    show = { kind: 'error', clear: true, title: `Error ${s.error_code}`, text: s.error_text || 'The arm reports an error.' };
  } else if (sit.link === 'live' && s.warn_code) {
    show = { kind: 'warn', clear: true, title: `Warning ${s.warn_code}`, text: s.warn_text || 'The arm reports a warning.' };
  }
  flag(alarm, 'hidden', !show);
  if (!show) return;
  data(alarm, 'kind', show.kind);
  put($('alarm-title'), show.title);
  put($('alarm-text'), show.text);
  flag($('btn-clear-alarm'), 'hidden', !show.clear);
}

function paintPower(s, sit, live, ready) {
  const enable = $('btn-enable');
  const on = live && s.enabled && (s.ready || s.moving);
  enable.classList.toggle('is-on', on);
  put(enable, on ? 'Enabled' : 'Enable');
  flag(enable, 'disabled', !live || on || Boolean(s.error_code));
  flag($('btn-disable'), 'disabled', !live || !s.enabled);
  flag($('btn-clear'), 'disabled', !live || !(s.error_code || s.warn_code || s.gripper.error_code));

  const hint = $('power-hint');
  put(hint, sit.why);
  data(hint, 'tone', sit.why ? 'lock' : '');

}

function paintSpeed(s, live) {
  for (const [id, key, cap] of [['speed-joint', 'joint', 'max_joint'], ['speed-linear', 'linear', 'max_linear']]) {
    const slider = $(id);
    flag(slider, 'disabled', !ui.online || !s);
    if (!s || !s.speed || ui.holding.has(slider)) continue;
    if (Number(slider.max) !== s.speed[cap]) slider.max = String(s.speed[cap]);
    const value = String(Math.round(s.speed[key]));
    if (slider.value !== value) slider.value = value;
    put($(`${id}-out`), value);
  }
}

function paintJoints(s, ready) {
  const idle = ready && !s.moving;

  // A preview only lives while the arm could act on it.
  if (ui.targets && !ready) ui.targets = null;
  if (ui.heading !== ui.targets) ui.heading = null;
  if (ui.targets && idle && ui.holding.size === 0
      && ui.targets.every((target, i) => Math.abs(target - s.joints[i]) < ARRIVED_DEG)) {
    ui.targets = null;
  }

  let pending = false;
  ui.rows.forEach((row, i) => {
    const actual = s ? s.joints[i] : 0;
    const target = ui.targets ? ui.targets[i] : actual;
    const differs = Boolean(ui.targets) && Math.abs(target - actual) >= ARRIVED_DEG;
    pending = pending || differs;

    row.root.classList.toggle('is-pending', differs);
    row.track.style.setProperty('--actual', String((actual - row.min) / (row.max - row.min)));
    // No new target while the arm is moving: it would be worked out from
    // wherever the arm happened to be at that instant.
    flag(row.slider, 'disabled', !idle);
    flag(row.field, 'disabled', !idle);
    if (!idle) ui.holding.delete(row.slider);
    flag(row.minus, 'disabled', !idle);
    flag(row.plus, 'disabled', !idle);
    if (!ui.holding.has(row.slider)) {
      const value = String(Math.round(target * 10) / 10);
      if (row.slider.value !== value) row.slider.value = value;
    }
    if (document.activeElement !== row.field) {
      const text = s ? number(target) : '';
      if (row.field.value !== text) row.field.value = text;
    }
  });

  if (ui.view) ui.view.setGhost(pending ? ui.targets : null);

  const move = $('btn-move');
  flag(move, 'disabled', !idle || !pending);
  move.classList.toggle('is-armed', idle && pending);
  flag($('btn-reset'), 'disabled', !ui.targets);
  flag($('btn-home'), 'disabled', !idle);

  let hint = '';
  if (pending && ready) {
    if (!s.moving) hint = 'The orange arm is a preview. Nothing moves until you press Move to target.';
    else if (ui.heading) hint = 'Moving. The orange arm is where it will stop.';
    else hint = 'Moving. The orange arm is still only a preview.';
  }
  put($('joints-hint'), hint);
}

function paintLineJog(s, live, ready) {
  const level = !live || s.level;
  const idle = ready && !s.moving;
  for (const key of document.querySelectorAll('[data-cart]')) flag(key, 'disabled', !idle || !level);
  flag($('level-notice'), 'hidden', level);
  flag($('btn-level'), 'disabled', !idle);
}

function paintGripper(s, live) {
  const g = live ? s.gripper : null;
  const badge = $('gripper-badge');
  let label = '—';
  let tone = '';
  let hint = '';
  if (g) {
    if (g.error_code) {
      label = `Error ${g.error_code}`;
      tone = 'fault';
      hint = `${g.error_text} Press Clear error (under Power), then Enable here.`;
    } else if (!g.available) {
      label = 'Not answering';
      hint = 'The gripper is not answering. It has no power while the arm’s emergency stop is pressed in. '
        + 'Enable also sets up the tool port for it.';
    } else if (!g.enabled) {
      label = 'Off';
    } else {
      label = g.moving ? 'Moving' : g.position === 'unknown' ? 'On' : g.position;
      tone = 'on';
    }
  }
  put(badge, label);
  data(badge, 'tone', tone);
  put($('gripper-hint'), hint);

  const enable = $('btn-grip-enable');
  put(enable, g && g.enabled ? 'Enabled' : 'Enable');
  enable.classList.toggle('is-on', Boolean(g && g.enabled));
  flag(enable, 'disabled', !g || g.enabled);
  flag($('btn-grip-open'), 'disabled', !g || !g.enabled);
  flag($('btn-grip-close'), 'disabled', !g || !g.enabled);
  flag($('speed-grip'), 'disabled', !g || !g.enabled);
}

function paintReadout(s, live) {
  const ids = ['tcp-x', 'tcp-y', 'tcp-z', 'tcp-roll', 'tcp-pitch', 'tcp-yaw'];
  ids.forEach((id, i) => {
    let value = live ? s.tcp[i] : NaN;
    if (i >= 3 && value <= -179.95) value += 360;     // show -180 and 180 the same way
    put($(id), number(value));
  });
}

// ---------------------------------------------------------------- building

function buildJointRows(model) {
  const host = $('joints');
  model.joints.forEach((joint, i) => {
    const [min, max] = joint.limits.map(Number);   // numbers only: they go into markup below
    const n = i + 1;
    const root = document.createElement('div');
    root.className = 'joint';
    root.innerHTML = `
      <div class="joint__name"><b>J${n}</b><span>${JOINT_ROLES[i] || ''}</span></div>
      <button class="key key--jog" type="button" aria-label="Jog J${n} negative">−</button>
      <div class="joint__track">
        <input type="range" min="${min}" max="${max}" step="0.1" aria-label="J${n} target angle">
        <span class="joint__tick"></span>
      </div>
      <button class="key key--jog" type="button" aria-label="Jog J${n} positive">+</button>
      <div class="joint__field">
        <input class="joint__value" type="number" min="${min}" max="${max}" step="0.1" aria-label="J${n} angle in degrees">
      </div>`;
    const [minus, plus] = root.querySelectorAll('button');
    const slider = root.querySelector('input[type="range"]');
    const field = root.querySelector('.joint__value');
    const track = root.querySelector('.joint__track');
    track.style.setProperty('--zero', String((0 - min) / (max - min)));

    const hold = () => ui.holding.add(slider);
    const release = () => {
      ui.holding.delete(slider);
      schedulePaint();
    };
    slider.addEventListener('pointerdown', hold);
    slider.addEventListener('pointerup', release);
    slider.addEventListener('pointercancel', release);
    slider.addEventListener('blur', release);
    slider.addEventListener('change', release);
    slider.addEventListener('input', () => setTarget(i, Number(slider.value)));
    field.addEventListener('change', () => {
      if (field.value.trim() !== '') setTarget(i, Number(field.value));
      field.blur();
    });
    minus.addEventListener('click', () => jogJoint(n, -1));
    plus.addEventListener('click', () => jogJoint(n, 1));
    for (const [on, off] of [['mouseenter', 'mouseleave'], ['focusin', 'focusout']]) {
      root.addEventListener(on, () => ui.view && ui.view.highlight(n));
      root.addEventListener(off, () => ui.view && ui.view.highlight(null));
    }

    host.append(root);
    ui.rows.push({ root, slider, field, track, minus, plus, min, max });
  });
}

function setTarget(index, value) {
  const s = ui.state;
  if (!free() || !Number.isFinite(value)) return;   // only from rest: see paintJoints
  const [min, max] = ui.model.joints[index].limits;
  ui.heading = null;
  if (!ui.targets) ui.targets = s.joints.slice();
  ui.targets[index] = Math.min(max, Math.max(min, value));
  schedulePaint();
}

// ---------------------------------------------------------------- commands

function stop() {
  const button = $('btn-stop');
  button.classList.add('is-hit');
  setTimeout(() => button.classList.remove('is-hit'), 180);
  ui.targets = null;
  post('stop').then((reply) => {
    if (reply.ok && reply.state && reply.state.connected) toast('Stop sent. Press Enable to move again.', 'ok');
  });
}

function jogJoint(joint, sign) {
  if (!free()) return;
  ui.targets = null;
  post('jog_joint', { joint, delta: sign * ui.steps.joint });
}

function jogLine(key, sign) {
  if (!free()) return;
  ui.targets = null;
  const step = key === 'dyaw' ? ui.steps.yaw : ui.steps.linear;
  post('jog_cartesian', { [key]: sign * step });
}

function wire() {
  $('link-form').addEventListener('submit', async (event) => {
    event.preventDefault();
    const ip = $('ip').value.trim();
    const reply = await press($('btn-connect'), 'connect', ip ? { ip } : {});
    if (reply.ok) toast(`Connected to the arm at ${reply.state.ip}.`, 'ok');
  });
  $('ip').addEventListener('input', () => { ui.ipTouched = true; });
  $('btn-sim').addEventListener('click', async () => {
    const reply = await press($('btn-sim'), 'connect', { simulate: true });
    if (reply.ok) toast('Connected to a simulated arm. Nothing real will move.', 'ok');
  });
  $('btn-disconnect').addEventListener('click', () => press($('btn-disconnect'), 'disconnect'));

  $('btn-stop').addEventListener('click', stop);
  $('btn-enable').addEventListener('click', () => press($('btn-enable'), 'enable'));
  $('btn-disable').addEventListener('click', () => press($('btn-disable'), 'disable'));
  $('btn-clear').addEventListener('click', () => press($('btn-clear'), 'clear'));
  $('btn-clear-alarm').addEventListener('click', () => press($('btn-clear-alarm'), 'clear'));

  $('btn-move').addEventListener('click', async () => {
    if (!free() || !ui.targets) return;
    const sent = ui.targets;
    const reply = await press($('btn-move'), 'move_joints', { angles: sent });
    if (reply.ok && ui.targets === sent) {
      ui.heading = sent;                     // the arm is now on its way to this preview
      schedulePaint();
    }
  });
  $('btn-reset').addEventListener('click', () => {
    ui.targets = null;
    schedulePaint();
  });
  $('btn-home').addEventListener('click', () => {
    if (!free()) return;
    ui.targets = null;
    press($('btn-home'), 'home');
  });
  $('btn-level').addEventListener('click', () => {
    if (!free()) return;
    ui.targets = null;
    press($('btn-level'), 'level');
  });
  for (const key of document.querySelectorAll('[data-cart]')) {
    key.addEventListener('click', () => jogLine(key.dataset.cart, Number(key.dataset.sign)));
  }

  $('btn-grip-enable').addEventListener('click', () => press($('btn-grip-enable'), 'gripper', { action: 'enable' }));
  $('btn-grip-open').addEventListener('click', () => press($('btn-grip-open'), 'gripper', { action: 'open' }));
  $('btn-grip-close').addEventListener('click', () => press($('btn-grip-close'), 'gripper', { action: 'close' }));

  // Speed sliders send when released, not on every pixel of travel.
  for (const [id, send] of [
    ['speed-joint', (value) => post('speed', { joint: value })],
    ['speed-linear', (value) => post('speed', { linear: value })],
    ['speed-grip', (value) => post('gripper', { action: 'speed', speed: value })],
  ]) {
    const slider = $(id);
    slider.addEventListener('input', () => {
      ui.holding.add(slider);
      put($(`${id}-out`), slider.value);
    });
    slider.addEventListener('change', async () => {
      await send(Number(slider.value));
      ui.holding.delete(slider);
      schedulePaint();
    });
  }

  // Joints or straight line: two ways to move, one on screen at a time.
  const modes = [...$('move-mode').querySelectorAll('.chip')];
  const showMode = (mode) => {
    ui.mode = mode;
    ui.targets = null;                       // never leave a preview pending out of sight
    for (const chip of modes) chip.setAttribute('aria-checked', String(chip.dataset.mode === mode));
    $('mode-joints').hidden = mode !== 'joints';
    $('mode-line').hidden = mode !== 'line';
    schedulePaint();
  };
  for (const chip of modes) chip.addEventListener('click', () => showMode(chip.dataset.mode));
  showMode(ui.mode);

  // Step sizes.
  for (const [id, key] of [['steps-joint', 'joint'], ['steps-linear', 'linear'], ['steps-yaw', 'yaw']]) {
    const chips = [...$(id).querySelectorAll('.chip')];
    const choose = (value) => {
      ui.steps[key] = value;
      for (const chip of chips) chip.setAttribute('aria-checked', String(Number(chip.dataset.step) === value));
    };
    for (const chip of chips) chip.addEventListener('click', () => choose(Number(chip.dataset.step)));
    choose(ui.steps[key]);
  }

  for (const chip of document.querySelectorAll('[data-view]')) {
    chip.addEventListener('click', () => ui.view && ui.view.setView(chip.dataset.view));
  }

  // A key keeps the keyboard focus after a mouse click, and Enter presses the
  // focused key. Drop that focus, so a stray Enter cannot repeat the last
  // command. A key reached with Tab keeps it: pressing that is deliberate.
  document.addEventListener('click', (event) => {
    const button = event.target.closest('button');
    if (button && event.detail > 0) button.blur();
  });
  // Holding Enter down on a key is one press, not a stream of them.
  window.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && event.repeat && event.target instanceof Element
        && event.target.closest('button')) {
      event.preventDefault();
    }
  }, true);

  // Space and Esc are STOP. Swallowing Space also keeps it from "clicking"
  // whichever key happens to have the focus.
  const isStopKey = (event) => event.code === 'Space' || event.key === 'Escape';
  window.addEventListener('keydown', (event) => {
    if (!isStopKey(event)) return;
    event.preventDefault();
    event.stopPropagation();
    if (!event.repeat) stop();
  }, true);
  window.addEventListener('keyup', (event) => {
    if (!isStopKey(event)) return;
    event.preventDefault();
    event.stopPropagation();
  }, true);
}

// -------------------------------------------------------------------- boot

async function boot() {
  const veil = $('veil');
  try {
    const [model, first] = await Promise.all([
      fetch('/api/model').then((r) => r.json()),
      fetch('/api/state').then((r) => r.json()),
    ]);
    ui.model = model;
    ui.online = true;
    ui.state = first.state;
    ui.lastFrame = performance.now();
  } catch {
    veil.classList.add('is-error');
    put($('veil-text'), 'The panel program on this computer is not answering. Start it, then reload this page.');
    return;
  }

  const caps = ui.model.caps || {};
  if (caps.gripper_speed) $('speed-grip').max = String(caps.gripper_speed);
  ui.cad = ui.model.meshes && ui.model.meshes.source
    ? `CAD · ${ui.model.meshes.source.replace(/\.step$/i, '')}`
    : 'No CAD model';

  buildJointRows(ui.model);
  wire();
  paint();
  listen();

  // The page is "offline" if frames stop, even when the socket has not noticed yet.
  setInterval(() => {
    if (ui.online && performance.now() - ui.lastFrame > 1500) {
      ui.online = false;
      schedulePaint();
    }
  }, 400);

  try {
    ui.view = await createArmView($('viewport'), ui.model, {
      onProgress: (done, total) => put($('veil-text'), total ? `Loading model ${done} / ${total}` : 'Loading model'),
    });
    veil.classList.add('is-done');
    setTimeout(() => { veil.hidden = true; }, 450);
    if (ui.state) pose3d(ui.state);
    schedulePaint();
  } catch (cause) {
    console.warn('The 3D view could not start.', cause);
    veil.classList.add('is-error');
    put($('veil-text'), 'This browser cannot draw the 3D view (WebGL is unavailable). The controls still work.');
  }
}

boot();
