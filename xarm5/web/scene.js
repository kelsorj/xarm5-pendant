// The 3D view. It builds the arm from the same joint frames the driver uses
// (served at /api/model), hangs UFACTORY's CAD meshes on them, and poses the
// result from the joint angles the controller reports.
//
// The robot's frame is Z-up; three.js is Y-up. Everything robot-shaped lives
// under one group rotated -90 degrees about X, so robot (x, y, z) appears at
// three (x, z, -y) and all the numbers below stay in robot terms.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const RAD = Math.PI / 180;
const MODELS = '/static/models/';
const REACH_M = 0.7;                 // xArm 5 working radius

const INK = {
  enamel: 0xdcd8ce,
  flange: 0xb4b8bc,
  graphite: 0x2b2c2e,
  finger: 0xa3a8ad,
  signal: 0xff6a1a,
  bone: 0xe9e4d6,
  x: 0xff5d4f,
  y: 0x86d96b,
  z: 0x58a6ff,
};

const VIEWS = {
  iso: [1.75, 1.2, 2.05],
  front: [3.1, 0.5, 0.0],
  side: [0.14, 0.5, 3.1],
  top: [0.14, 3.3, 0.001],
};
const LOOK_AT = new THREE.Vector3(0.14, 0.36, 0);

// --------------------------------------------------------------- kinematics

/** Nested groups, one per joint. frames[0] is the base, frames[i] turns with joint i. */
function buildChain(joints) {
  const root = new THREE.Group();
  const frames = [root];
  const pivots = [];
  let parent = root;
  for (const joint of joints) {
    const origin = new THREE.Group();
    origin.position.fromArray(joint.xyz);
    // URDF roll-pitch-yaw is R = Rz(yaw) * Ry(pitch) * Rx(roll).
    origin.rotation.set(joint.rpy[0], joint.rpy[1], joint.rpy[2], 'ZYX');
    const pivot = new THREE.Group();
    origin.add(pivot);
    parent.add(origin);
    pivots.push(pivot);
    frames.push(pivot);
    parent = pivot;
  }
  return { root, frames, pivots };
}

function buildGripper(info) {
  const mount = new THREE.Group();
  mount.position.fromArray(info.attach.xyz);
  mount.rotation.set(info.attach.rpy[0], info.attach.rpy[1], info.attach.rpy[2], 'ZYX');
  const left = new THREE.Group();
  const right = new THREE.Group();
  mount.add(left, right);
  const gripper = {
    mount, left, right,
    origin: new THREE.Vector3().fromArray(info.finger_origin),
    axis: new THREE.Vector3().fromArray(info.finger_axis).normalize(),
    travel: info.travel,
  };
  poseGripper(gripper, 0);
  return gripper;
}

function poseGripper(gripper, open) {
  gripper.left.position.copy(gripper.origin).addScaledVector(gripper.axis, -gripper.travel * open);
  gripper.right.position.copy(gripper.origin).addScaledVector(gripper.axis, gripper.travel * open);
}

function dress(object, material, shadows) {
  object.traverse((node) => {
    if (!node.isMesh) return;
    node.material = material;
    node.castShadow = shadows;
    node.receiveShadow = shadows;
  });
  return object;
}

/** A stick figure for any link whose mesh could not be loaded. */
function stickLink(offset, material) {
  const group = new THREE.Group();
  const end = new THREE.Vector3().fromArray(offset);
  const length = end.length();
  if (length > 1e-6) {
    const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, length, 16), material);
    rod.position.copy(end).multiplyScalar(0.5);
    rod.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), end.clone().normalize());
    group.add(rod);
  }
  group.add(new THREE.Mesh(new THREE.SphereGeometry(0.03, 20, 14), material));
  return group;
}

/** One posable arm: the solid one, or the translucent target preview. */
function buildArm(model, parts, materialFor, shadows) {
  const chain = buildChain(model.joints);
  const names = model.meshes ? model.meshes.links : [];
  chain.frames.forEach((frame, index) => {
    const material = materialFor(index === 5 ? 'flange' : 'link', index);
    const part = parts[names[index]];
    if (part) {
      frame.add(dress(part.clone(true), material, shadows));
    } else {
      const next = model.joints[index];
      frame.add(dress(stickLink(next ? next.xyz : [0, 0, 0], material), material, shadows));
    }
  });

  let gripper = null;
  const info = model.meshes && model.meshes.gripper;
  if (info && parts[info.base]) {
    gripper = buildGripper(info);
    gripper.mount.add(dress(parts[info.base].clone(true), materialFor('gripper', 6), shadows));
    if (parts[info.left]) gripper.left.add(dress(parts[info.left].clone(true), materialFor('finger', 7), shadows));
    if (parts[info.right]) gripper.right.add(dress(parts[info.right].clone(true), materialFor('finger', 8), shadows));
    chain.frames[5].add(gripper.mount);
  }

  return {
    root: chain.root,
    frames: chain.frames,
    gripper,
    pose(degrees) {
      chain.pivots.forEach((pivot, i) => { pivot.rotation.z = degrees[i] * RAD; });
    },
    grip(open) {
      if (gripper) poseGripper(gripper, open);
    },
  };
}

// ------------------------------------------------------------------ dressing

function ghostMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: { uColor: { value: new THREE.Color(INK.signal) }, uPulse: { value: 1 } },
    vertexShader: /* glsl */`
      varying vec3 vNormal;
      varying vec3 vView;
      void main() {
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vNormal = normalize(normalMatrix * normal);
        vView = normalize(-mv.xyz);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: /* glsl */`
      uniform vec3 uColor;
      uniform float uPulse;
      varying vec3 vNormal;
      varying vec3 vView;
      void main() {
        float rim = 1.0 - abs(dot(normalize(vNormal), normalize(vView)));
        float alpha = (0.07 + 0.8 * pow(rim, 2.0)) * uPulse;
        gl_FragColor = vec4(uColor, alpha);
        #include <colorspace_fragment>
      }`,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
}

function textSprite(text, color, height, overlay = true) {
  const canvas = document.createElement('canvas');
  const scale = 4;
  const size = 64 * scale;
  const ctx = canvas.getContext('2d');
  const font = `700 ${size * 0.62}px "DIN Condensed", "DIN Alternate", "Bahnschrift", "Avenir Next Condensed", sans-serif`;
  ctx.font = font;
  canvas.width = Math.ceil(ctx.measureText(text).width) + size * 0.3;
  canvas.height = size;
  ctx.font = font;
  ctx.textBaseline = 'middle';
  ctx.fillStyle = `#${new THREE.Color(color).getHexString()}`;
  ctx.fillText(text, size * 0.15, size * 0.54);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
    map: texture, transparent: true, depthTest: !overlay, depthWrite: false, toneMapped: false,
  }));
  sprite.scale.set(height * canvas.width / canvas.height, height, 1);
  if (overlay) sprite.renderOrder = 10;
  return sprite;
}

function axisLine(direction, length, color, opacity = 1) {
  const end = new THREE.Vector3().fromArray(direction).multiplyScalar(length);
  const geometry = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), end]);
  return new THREE.Line(geometry, new THREE.LineBasicMaterial({
    color, transparent: opacity < 1, opacity, depthTest: false, toneMapped: false,
  }));
}

/** Base-frame compass on the floor, away from the arm so it is never hidden. */
function compass() {
  const group = new THREE.Group();
  group.position.set(-0.48, -0.48, 0.001);
  const length = 0.2;
  for (const [name, direction, color] of [['X', [1, 0, 0], INK.x], ['Y', [0, 1, 0], INK.y], ['Z', [0, 0, 1], INK.z]]) {
    const line = axisLine(direction, length, color);
    line.renderOrder = 9;
    group.add(line);
    const tip = new THREE.Mesh(new THREE.ConeGeometry(0.011, 0.04, 14),
      new THREE.MeshBasicMaterial({ color, depthTest: false, toneMapped: false }));
    tip.renderOrder = 9;
    tip.position.fromArray(direction).multiplyScalar(length);
    tip.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3().fromArray(direction));
    group.add(tip);
    const label = textSprite(name, color, 0.06);
    label.position.fromArray(direction).multiplyScalar(length + 0.06);
    group.add(label);
  }
  return group;
}

function floor() {
  const group = new THREE.Group();

  const shadow = new THREE.Mesh(new THREE.PlaneGeometry(8, 8), new THREE.ShadowMaterial({ opacity: 0.42 }));
  shadow.rotation.x = -Math.PI / 2;
  shadow.receiveShadow = true;
  group.add(shadow);

  const fine = new THREE.GridHelper(3, 30, INK.bone, INK.bone);        // 100 mm
  fine.material.transparent = true;
  fine.material.opacity = 0.07;
  fine.material.depthWrite = false;
  fine.position.y = 0.0006;
  const coarse = new THREE.GridHelper(3, 6, INK.bone, INK.bone);       // 500 mm
  coarse.material.transparent = true;
  coarse.material.opacity = 0.16;
  coarse.material.depthWrite = false;
  coarse.position.y = 0.0008;
  group.add(fine, coarse);

  const points = [];
  for (let i = 0; i <= 160; i += 1) {
    const a = (i / 160) * Math.PI * 2;
    points.push(new THREE.Vector3(Math.cos(a) * REACH_M, 0.001, Math.sin(a) * REACH_M));
  }
  const ring = new THREE.Line(new THREE.BufferGeometry().setFromPoints(points),
    new THREE.LineDashedMaterial({
      color: INK.signal, dashSize: 0.028, gapSize: 0.02, transparent: true, opacity: 0.55, depthWrite: false,
    }));
  ring.computeLineDistances();
  group.add(ring);

  const label = textSprite('REACH 700', INK.signal, 0.045, false);   // the arm may hide it
  label.material.opacity = 0.75;
  label.position.set(REACH_M * Math.cos(0.42) + 0.09, 0.03, -REACH_M * Math.sin(0.42));
  group.add(label);
  return group;
}

function tcpMarker() {
  const group = new THREE.Group();
  for (const [direction, color] of [[[1, 0, 0], INK.x], [[0, 1, 0], INK.y], [[0, 0, 1], INK.z]]) {
    const line = axisLine(direction, 0.07, color);
    line.renderOrder = 9;
    group.add(line);
  }
  const dot = new THREE.Mesh(new THREE.SphereGeometry(0.006, 14, 10),
    new THREE.MeshBasicMaterial({ color: INK.bone, depthTest: false, toneMapped: false }));
  dot.renderOrder = 9;
  group.add(dot);
  return group;
}

// ---------------------------------------------------------------- the view

/**
 * Put a live 3D arm inside `container`.
 *
 * `model` is the /api/model payload. Throws if the browser has no WebGL.
 * Returns the handles the panel drives: setJoints, setGhost, setGripper,
 * setTcpOffset, highlight, setView.
 */
export async function createArmView(container, model, { onProgress = () => {} } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.95;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.domElement.setAttribute('aria-label', '3D view of the arm');
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.42;
  pmrem.dispose();

  const key = new THREE.DirectionalLight(0xfff2de, 1.9);
  key.position.set(1.3, 2.7, 1.5);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.bias = -0.0003;
  key.shadow.normalBias = 0.012;
  Object.assign(key.shadow.camera, { left: -1.2, right: 1.2, top: 1.2, bottom: -1.2, near: 0.1, far: 7 });
  const rim = new THREE.DirectionalLight(0xff8b45, 0.9);
  rim.position.set(-1.6, 0.9, -1.4);
  scene.add(key, rim, new THREE.HemisphereLight(0xdde6ff, 0x161614, 0.22));
  scene.add(floor());

  const world = new THREE.Group();
  world.rotation.x = -Math.PI / 2;
  world.add(compass());
  scene.add(world);

  const camera = new THREE.PerspectiveCamera(31, 1, 0.05, 40);
  camera.position.fromArray(VIEWS.iso);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(LOOK_AT);
  controls.enableDamping = true;
  controls.dampingFactor = 0.09;
  controls.minDistance = 0.35;
  controls.maxDistance = 6;
  controls.maxPolarAngle = Math.PI * 0.56;
  controls.update();

  // ---- meshes
  const files = [];
  if (model.meshes) {
    files.push(...model.meshes.links);
    const g = model.meshes.gripper;
    if (g) files.push(g.base, g.left, g.right);
  }
  const loader = new GLTFLoader();
  const parts = {};
  let loaded = 0;
  onProgress(0, files.length);
  await Promise.all(files.map(async (file) => {
    try {
      parts[file] = (await loader.loadAsync(MODELS + file)).scene;
    } catch (cause) {
      console.warn(`3D model ${file} could not be loaded; drawing that link as a stick.`, cause);
    }
    loaded += 1;
    onProgress(loaded, files.length);
  }));

  const solidMaterials = [];
  const solid = buildArm(model, parts, (kind, index) => {
    const look = {
      link: { color: INK.enamel, roughness: 0.4, metalness: 0.0 },
      flange: { color: INK.flange, roughness: 0.32, metalness: 0.85 },
      gripper: { color: INK.graphite, roughness: 0.55, metalness: 0.25 },
      finger: { color: INK.finger, roughness: 0.38, metalness: 0.7 },
    }[kind];
    const material = new THREE.MeshStandardMaterial({ ...look, emissive: INK.signal, emissiveIntensity: 0 });
    solidMaterials[index] = material;
    return material;
  }, true);
  world.add(solid.root);

  const haze = ghostMaterial();
  const ghost = buildArm(model, parts, () => haze, false);
  ghost.root.visible = false;
  ghost.root.traverse((node) => { node.renderOrder = 5; });
  world.add(ghost.root);

  const tcp = tcpMarker();
  solid.frames[5].add(tcp);

  // ---- animation state
  const count = model.joints.length;
  const shown = new Array(count).fill(0);
  const wanted = new Array(count).fill(0);
  let posed = false;
  let gripShown = 0.5;
  let gripWanted = 0.5;
  let ghostOn = false;
  let flight = null;           // camera move between named views
  let dirty = true;
  let last = performance.now();
  solid.pose(shown);
  solid.grip(gripShown);
  ghost.grip(gripShown);

  function resize() {
    const width = Math.max(1, container.clientWidth);
    const height = Math.max(1, container.clientHeight);
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    dirty = true;
  }
  new ResizeObserver(resize).observe(container);
  resize();

  function frame(now) {
    requestAnimationFrame(frame);
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    let changed = dirty;
    dirty = false;

    // Ease toward the newest report so 20 Hz data draws as smooth motion.
    const blend = 1 - Math.exp(-dt * 22);
    let moved = false;
    for (let i = 0; i < count; i += 1) {
      const gap = wanted[i] - shown[i];
      if (Math.abs(gap) > 1e-3) {
        shown[i] += gap * blend;
        moved = true;
      } else if (gap !== 0) {
        shown[i] = wanted[i];
        moved = true;
      }
    }
    if (moved) {
      solid.pose(shown);
      changed = true;
    }

    const gripGap = gripWanted - gripShown;
    if (Math.abs(gripGap) > 1e-3) {
      gripShown += gripGap * (1 - Math.exp(-dt * 9));
      solid.grip(gripShown);
      ghost.grip(gripShown);
      changed = true;
    }

    if (ghostOn) {
      haze.uniforms.uPulse.value = 0.82 + 0.18 * Math.sin(now / 420);
      changed = true;
    }

    if (flight) {
      flight.t = Math.min(1, flight.t + dt / 0.55);
      const ease = 1 - Math.pow(1 - flight.t, 3);
      camera.position.lerpVectors(flight.from, flight.to, ease);
      controls.target.lerpVectors(flight.fromTarget, LOOK_AT, ease);
      if (flight.t >= 1) flight = null;
      changed = true;
    }

    changed = controls.update() || changed;
    if (changed) renderer.render(scene, camera);
  }
  requestAnimationFrame(frame);

  const valid = (degrees) => Array.isArray(degrees) && degrees.length === count
    && degrees.every((value) => Number.isFinite(value));

  return {
    /** Pose the solid arm. The first pose (and any `snap`) jumps; later ones ease. */
    setJoints(degrees, snap = false) {
      if (!valid(degrees)) return;
      for (let i = 0; i < count; i += 1) wanted[i] = degrees[i];
      if (!posed || snap) {
        for (let i = 0; i < count; i += 1) shown[i] = degrees[i];
        solid.pose(shown);
        posed = true;
        dirty = true;
      }
    },
    /** Show the translucent target arm at `degrees`, or hide it with null. */
    setGhost(degrees) {
      const on = valid(degrees);
      if (on) ghost.pose(degrees);
      if (on !== ghostOn || on) dirty = true;
      ghostOn = on;
      ghost.root.visible = on;
    },
    /** 0 = closed, 1 = open; null leaves the fingers half-way (position unknown). */
    setGripper(open) {
      gripWanted = Number.isFinite(open) ? Math.min(1, Math.max(0, open)) : 0.5;
    },
    /** Where the controller's tool point sits relative to the flange (mm, degrees). */
    setTcpOffset(offset) {
      if (!Array.isArray(offset) || offset.length < 6 || !offset.every(Number.isFinite)) return;
      tcp.position.set(offset[0] / 1000, offset[1] / 1000, offset[2] / 1000);
      tcp.rotation.set(offset[3] * RAD, offset[4] * RAD, offset[5] * RAD, 'ZYX');
      dirty = true;
    },
    /** Tint the link that joint `number` (1-based) turns; null clears it. */
    highlight(number) {
      solidMaterials.forEach((material, index) => {
        if (material) material.emissiveIntensity = index === number ? 0.38 : 0;
      });
      dirty = true;
    },
    setView(name) {
      const to = VIEWS[name];
      if (!to) return;
      flight = {
        t: 0,
        from: camera.position.clone(),
        to: new THREE.Vector3().fromArray(to),
        fromTarget: controls.target.clone(),
      };
    },
  };
}
