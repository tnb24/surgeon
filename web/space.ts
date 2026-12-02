// The 3D view of the network: one flat square for each layer, one point for each neuron.
// The class owns the WebGL scene. React gives it frames and reads picks.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GRID_COLUMNS, LAYERS, NEURONS } from "./api";

export const GRID_ROWS = NEURONS / GRID_COLUMNS;
export const COUNT = LAYERS * NEURONS;
const SIZE = 2; // Side of one layer square, in scene units.
const GAP = 0.6; // Distance between two layer squares.
const MAX_LINKS = 640;
const MAX_MARKS = 16;
const PULSE_MS = 650; // Time for the glow of a layer to fade after the wave.
const IDLE_SWEEP_MS = 5200;
const DRAG_PIXELS = 5; // A pointer that moves more than this distance drags.
// Camera zoom = FIT × free width / height. With this value, the network fills the free width.
const FIT = 1.06;
const ZOOM = { min: 0.5, max: 1.3 };

// One display frame. `level` is in [-1, 1]: the size gives the brightness,
// and the sign selects the color. `warm` is in [0, 1]: the share of the
// intervention color. Index = layer × NEURONS + neuron.
export type Frame = {
  level: Float32Array;
  warm: Float32Array;
  links: Link[];
};
// A line from a neuron to a neuron that its edit changes. Weight is in [0, 1].
export type Link = { from: number; to: number; weight: number };
export type Pick = { layer: number; neuron: number };
type Handlers = {
  onHover: (pick: Pick | null) => void;
  onPick: (pick: Pick) => void;
};

const layerX = (layer: number) => (layer - (LAYERS - 1) / 2) * GAP;

// Write the scene position of one neuron to `out`.
function neuronPosition(index: number, out: THREE.Vector3) {
  const layer = Math.floor(index / NEURONS);
  const n = index % NEURONS;
  const column = n % GRID_COLUMNS;
  const row = Math.floor(n / GRID_COLUMNS);
  return out.set(
    layerX(layer),
    (0.5 - (row + 0.5) / GRID_ROWS) * SIZE,
    ((column + 0.5) / GRID_COLUMNS - 0.5) * SIZE,
  );
}

const neuronVertex = /* glsl */ `
  uniform float uPulse[${LAYERS}];
  uniform float uScale;
  attribute float aLevel;
  attribute float aWarm;
  attribute float aLayer;
  varying vec3 vColor;
  varying float vStrength;
  const vec3 ICE = vec3(0.56, 0.84, 1.0);
  const vec3 VIOLET = vec3(0.74, 0.56, 1.0);
  const vec3 AMBER = vec3(1.0, 0.62, 0.28);
  const vec3 DUST = vec3(0.5, 0.66, 0.95);
  void main() {
    vec4 view = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * view;
    int layer = int(aLayer + 0.5);
    float pulse = uPulse[layer];
    float level = abs(aLevel);
    float lit = level * (1.0 + 0.9 * pulse);
    vStrength = 0.085 + 0.1 * pulse + 1.1 * lit;
    vec3 hue = mix(aLevel < 0.0 ? VIOLET : ICE, AMBER, aWarm);
    vColor = mix(DUST, hue, clamp(level * 4.0 + aWarm, 0.0, 1.0));
    gl_PointSize = clamp((0.021 + 0.1 * lit) * uScale / -view.z, 1.0, 48.0);
  }
`;
const neuronFragment = /* glsl */ `
  varying vec3 vColor;
  varying float vStrength;
  void main() {
    float d = length(gl_PointCoord - 0.5) * 2.0;
    if (d > 1.0) discard;
    float core = smoothstep(0.5, 0.0, d);
    float halo = pow(1.0 - d, 2.4) * 0.5;
    gl_FragColor = vec4(vColor * (core + halo) * vStrength, 1.0);
  }
`;
// A ring around one point. Used for the selection, the hover, and the edits.
const ringVertex = /* glsl */ `
  uniform float uScale;
  uniform float uSize;
  void main() {
    vec4 view = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * view;
    gl_PointSize = clamp(uSize * uScale / -view.z, 8.0, 64.0);
  }
`;
const ringFragment = /* glsl */ `
  uniform vec3 uColor;
  uniform float uOpacity;
  void main() {
    float d = length(gl_PointCoord - 0.5) * 2.0;
    float ring = smoothstep(0.16, 0.0, abs(d - 0.78));
    float glow = smoothstep(1.0, 0.6, d) * 0.12;
    gl_FragColor = vec4(uColor * (ring + glow) * uOpacity, 1.0);
  }
`;

function ringMaterial(color: number, size: number, opacity: number) {
  return new THREE.ShaderMaterial({
    vertexShader: ringVertex,
    fragmentShader: ringFragment,
    uniforms: {
      uScale: { value: 1 },
      uSize: { value: size },
      uColor: { value: new THREE.Color(color) },
      uOpacity: { value: opacity },
    },
    transparent: true,
    depthWrite: false,
    depthTest: false,
    blending: THREE.AdditiveBlending,
  });
}

export class NeuronSpace {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(34, 1, 0.1, 200);
  private controls: OrbitControls;
  private neurons: THREE.Points;
  private level: THREE.BufferAttribute;
  private warm: THREE.BufferAttribute;
  private uniforms: Record<string, THREE.IUniform>;
  private fills: THREE.Mesh[] = [];
  private outlines: THREE.LineLoop[] = [];
  private links: THREE.LineSegments;
  private selection: THREE.Points;
  private hover: THREE.Points;
  private marks: THREE.Points;
  private raycaster = new THREE.Raycaster();
  private pointer = new THREE.Vector2();
  private observer: ResizeObserver;
  private frameId = 0;
  private still = matchMedia("(prefers-reduced-motion: reduce)").matches;

  // The frame that the wave is writing, and the layers it has reached.
  private frame: Frame | null = null;
  private sweepStart = 0;
  private sweepMs = 0;
  private reached: boolean[] = Array(LAYERS).fill(true);
  private pulseAt: number[] = Array(LAYERS).fill(-1e9);
  private hasData = false;
  private idleStart = performance.now();

  private focusLayer = 0;
  private selected = -1;
  private hovered = -1;
  private labels: (HTMLElement | null)[] = [];
  private tags: Record<"selected" | "hover", HTMLElement | null> = {
    selected: null,
    hover: null,
  };
  private down: { x: number; y: number } | null = null;
  private insets = { left: 0, right: 0 };

  constructor(
    private container: HTMLElement,
    private handlers: Handlers,
  ) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.setClearColor(0x000000, 0);
    const canvas = this.renderer.domElement;
    container.prepend(canvas);

    this.camera.position.set(-8.3, 2.7, 9.4);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.set(-0.8, -0.05, 0);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.enablePan = false;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 18;
    this.controls.rotateSpeed = 0.6;
    this.controls.zoomSpeed = 0.6;

    this.buildPlanes();

    const positions = new Float32Array(COUNT * 3);
    const layers = new Float32Array(COUNT);
    const v = new THREE.Vector3();
    for (let i = 0; i < COUNT; i++) {
      neuronPosition(i, v).toArray(positions, i * 3);
      layers[i] = Math.floor(i / NEURONS);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("aLayer", new THREE.BufferAttribute(layers, 1));
    this.level = new THREE.BufferAttribute(new Float32Array(COUNT), 1);
    this.warm = new THREE.BufferAttribute(new Float32Array(COUNT), 1);
    this.level.setUsage(THREE.DynamicDrawUsage);
    this.warm.setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute("aLevel", this.level);
    geometry.setAttribute("aWarm", this.warm);
    this.uniforms = {
      uPulse: { value: Array(LAYERS).fill(0) },
      uScale: { value: 1 },
    };
    this.neurons = new THREE.Points(
      geometry,
      new THREE.ShaderMaterial({
        vertexShader: neuronVertex,
        fragmentShader: neuronFragment,
        uniforms: this.uniforms,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
    );
    this.neurons.frustumCulled = false;
    this.scene.add(this.neurons);

    const linkGeometry = new THREE.BufferGeometry();
    linkGeometry.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(MAX_LINKS * 6), 3),
    );
    linkGeometry.setAttribute(
      "color",
      new THREE.BufferAttribute(new Float32Array(MAX_LINKS * 6), 3),
    );
    linkGeometry.setDrawRange(0, 0);
    this.links = new THREE.LineSegments(
      linkGeometry,
      new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
    );
    this.links.frustumCulled = false;
    this.scene.add(this.links);

    this.selection = this.marker(1, ringMaterial(0xf2f7ff, 0.17, 1));
    this.hover = this.marker(1, ringMaterial(0x9fd8ff, 0.12, 0.7));
    this.marks = this.marker(MAX_MARKS, ringMaterial(0xffa552, 0.12, 0.9));

    canvas.addEventListener("pointerdown", this.onPointerDown);
    canvas.addEventListener("pointermove", this.onPointerMove);
    canvas.addEventListener("pointerup", this.onPointerUp);
    canvas.addEventListener("pointerleave", this.onPointerLeave);
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(container);
    this.resize();
    this.frameId = requestAnimationFrame(this.tick);
  }

  private marker(count: number, material: THREE.ShaderMaterial) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(new Float32Array(count * 3), 3),
    );
    geometry.setDrawRange(0, 0);
    const points = new THREE.Points(geometry, material);
    points.frustumCulled = false;
    points.renderOrder = 2;
    this.scene.add(points);
    return points;
  }

  private buildPlanes() {
    const half = SIZE / 2;
    const square = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, half, -half),
      new THREE.Vector3(0, half, half),
      new THREE.Vector3(0, -half, half),
      new THREE.Vector3(0, -half, -half),
    ]);
    const plane = new THREE.PlaneGeometry(SIZE, SIZE).rotateY(Math.PI / 2);
    for (let layer = 0; layer < LAYERS; layer++) {
      const fill = new THREE.Mesh(
        plane,
        new THREE.MeshBasicMaterial({
          color: 0x5aa6ff,
          transparent: true,
          opacity: 0.03,
          side: THREE.DoubleSide,
          depthWrite: false,
          blending: THREE.AdditiveBlending,
        }),
      );
      fill.position.x = layerX(layer);
      fill.userData.layer = layer;
      const outline = new THREE.LineLoop(
        square,
        new THREE.LineBasicMaterial({
          color: 0x9fcfff,
          transparent: true,
          opacity: 0.2,
          depthWrite: false,
          blending: THREE.AdditiveBlending,
        }),
      );
      outline.position.x = layerX(layer);
      this.fills.push(fill);
      this.outlines.push(outline);
      this.scene.add(fill, outline);
    }
  }

  // Show a frame. With a sweep time, a wave writes the layers from first to last.
  show(frame: Frame | null, sweepMs: number) {
    this.frame = frame;
    this.hasData = !!frame;
    this.sweepStart = performance.now();
    this.sweepMs = this.still ? 0 : sweepMs;
    this.reached.fill(false);
    if (!frame) {
      this.level.array.fill(0);
      this.warm.array.fill(0);
      this.level.needsUpdate = this.warm.needsUpdate = true;
      this.reached.fill(true);
      this.setLinks([], 0);
      this.idleStart = performance.now();
    }
  }

  select(layer: number, neuron: number) {
    this.focusLayer = layer;
    this.selected = layer * NEURONS + neuron;
    this.placeMarkers(this.selection, [this.selected]);
  }

  setEdits(ids: Pick[]) {
    this.placeMarkers(
      this.marks,
      ids.slice(0, MAX_MARKS).map((e) => e.layer * NEURONS + e.neuron),
    );
  }

  setLabels(elements: (HTMLElement | null)[]) {
    this.labels = elements;
  }

  setTag(name: "selected" | "hover", element: HTMLElement | null) {
    this.tags[name] = element;
  }

  // Keep the network in the free space between the side panels (CSS pixels).
  setInsets(left: number, right: number) {
    this.insets = { left, right };
    this.resize();
  }

  dispose() {
    cancelAnimationFrame(this.frameId);
    this.observer.disconnect();
    const canvas = this.renderer.domElement;
    canvas.removeEventListener("pointerdown", this.onPointerDown);
    canvas.removeEventListener("pointermove", this.onPointerMove);
    canvas.removeEventListener("pointerup", this.onPointerUp);
    canvas.removeEventListener("pointerleave", this.onPointerLeave);
    this.controls.dispose();
    this.scene.traverse((object) => {
      const item = object as THREE.Mesh;
      item.geometry?.dispose();
      const material = item.material as THREE.Material | undefined;
      material?.dispose();
    });
    this.renderer.dispose();
    canvas.remove();
  }

  private placeMarkers(points: THREE.Points, ids: number[]) {
    const attribute = points.geometry.getAttribute(
      "position",
    ) as THREE.BufferAttribute;
    const v = new THREE.Vector3();
    ids.forEach((id, i) =>
      neuronPosition(id, v).toArray(attribute.array, i * 3),
    );
    attribute.needsUpdate = true;
    points.geometry.setDrawRange(0, ids.length);
  }

  // Write the links whose target layer the wave reached.
  private setLinks(links: Link[], reachedLayers: number) {
    const geometry = this.links.geometry;
    const position = geometry.getAttribute("position") as THREE.BufferAttribute;
    const color = geometry.getAttribute("color") as THREE.BufferAttribute;
    const a = new THREE.Vector3();
    const b = new THREE.Vector3();
    let count = 0;
    for (const link of links) {
      if (count >= MAX_LINKS) break;
      if (Math.floor(link.to / NEURONS) >= reachedLayers) continue;
      neuronPosition(link.from, a).toArray(position.array, count * 6);
      neuronPosition(link.to, b).toArray(position.array, count * 6 + 3);
      const strength = 0.12 + 0.6 * link.weight;
      color.array.set(
        [
          0.9 * strength,
          0.55 * strength,
          0.25 * strength,
          strength,
          0.7 * strength,
          0.5 * strength,
        ],
        count * 6,
      );
      count++;
    }
    position.needsUpdate = color.needsUpdate = true;
    geometry.setDrawRange(0, count * 2);
  }

  private resize() {
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    if (!width || !height) return;
    this.renderer.setSize(width, height, false);
    // Center the network in the free space, and scale it to the free width.
    const { left, right } = this.insets;
    const free = Math.max(1, width - left - right);
    this.camera.aspect = width / height;
    this.camera.zoom = THREE.MathUtils.clamp(
      (FIT * free) / height,
      ZOOM.min,
      ZOOM.max,
    );
    this.camera.setViewOffset(
      width,
      height,
      (right - left) / 2,
      0,
      width,
      height,
    );
    this.camera.updateProjectionMatrix();
    const scale =
      (height * this.renderer.getPixelRatio() * this.camera.zoom) /
      (2 * Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2)));
    this.uniforms.uScale.value = scale;
    for (const points of [this.selection, this.hover, this.marks])
      (points.material as THREE.ShaderMaterial).uniforms.uScale.value = scale;
  }

  private tick = (now: number) => {
    this.frameId = requestAnimationFrame(this.tick);
    this.controls.update();
    this.advanceSweep(now);
    if (!this.hasData && !this.still) {
      // Without data, a faint wave shows the direction of the flow.
      const front =
        (((now - this.idleStart) % IDLE_SWEEP_MS) / IDLE_SWEEP_MS) *
        LAYERS *
        1.6;
      for (let layer = 0; layer < LAYERS; layer++)
        if (Math.abs(front - layer) < 0.5) this.pulseAt[layer] = now;
    }
    const pulse = this.uniforms.uPulse.value as number[];
    for (let layer = 0; layer < LAYERS; layer++) {
      pulse[layer] = Math.exp(-(now - this.pulseAt[layer]) / PULSE_MS);
      const focus = layer === this.focusLayer ? 1 : 0;
      (this.fills[layer].material as THREE.MeshBasicMaterial).opacity =
        0.05 + 0.02 * focus + 0.06 * pulse[layer];
      (this.outlines[layer].material as THREE.LineBasicMaterial).opacity =
        0.42 + 0.2 * focus + 0.35 * pulse[layer];
    }
    this.renderer.render(this.scene, this.camera);
    this.placeOverlays();
  };

  private advanceSweep(now: number) {
    const frame = this.frame;
    if (!frame || this.reached.every(Boolean)) return;
    const front = this.sweepMs
      ? ((now - this.sweepStart) / this.sweepMs) * LAYERS
      : LAYERS;
    let changed = false;
    let reachedLayers = 0;
    for (let layer = 0; layer < LAYERS; layer++) {
      if (!this.reached[layer] && front >= layer) {
        const start = layer * NEURONS;
        (this.level.array as Float32Array).set(
          frame.level.subarray(start, start + NEURONS),
          start,
        );
        (this.warm.array as Float32Array).set(
          frame.warm.subarray(start, start + NEURONS),
          start,
        );
        this.reached[layer] = true;
        this.pulseAt[layer] = this.sweepMs ? now : -1e9;
        changed = true;
      }
      if (this.reached[layer]) reachedLayers = layer + 1;
    }
    if (changed) {
      this.level.needsUpdate = this.warm.needsUpdate = true;
      this.setLinks(frame.links, reachedLayers);
    }
  }

  // Move the DOM labels and tags to the screen positions of their anchors.
  private placeOverlays() {
    const v = new THREE.Vector3();
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    const place = (
      element: HTMLElement | null,
      point: THREE.Vector3 | null,
    ) => {
      if (!element) return;
      if (!point) {
        element.style.opacity = "0";
        return;
      }
      point.project(this.camera);
      const visible = point.z < 1;
      element.style.opacity = visible ? "" : "0";
      element.style.transform = `translate(${((point.x + 1) / 2) * width}px, ${((1 - point.y) / 2) * height}px)`;
    };
    this.labels.forEach((element, layer) =>
      place(element, v.set(layerX(layer), SIZE / 2 + 0.07, -SIZE / 2)),
    );
    place(
      this.tags.selected,
      this.selected < 0 ? null : neuronPosition(this.selected, v),
    );
    place(
      this.tags.hover,
      this.hovered < 0 ? null : neuronPosition(this.hovered, v),
    );
  }

  // Return the neuron under the pointer. The focus layer wins over nearer layers.
  private pickAt(event: PointerEvent): Pick | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -((event.clientY - rect.top) / rect.height) * 2 + 1,
    );
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects(this.fills, false);
    if (!hits.length) return null;
    const hit =
      hits.find((h) => h.object.userData.layer === this.focusLayer) ?? hits[0];
    const layer = hit.object.userData.layer as number;
    const u = hit.point.z / SIZE + 0.5;
    const v = 0.5 - hit.point.y / SIZE;
    const column = THREE.MathUtils.clamp(
      Math.floor(u * GRID_COLUMNS),
      0,
      GRID_COLUMNS - 1,
    );
    const row = THREE.MathUtils.clamp(
      Math.floor(v * GRID_ROWS),
      0,
      GRID_ROWS - 1,
    );
    return { layer, neuron: row * GRID_COLUMNS + column };
  }

  private onPointerDown = (event: PointerEvent) => {
    this.down = { x: event.clientX, y: event.clientY };
  };

  private onPointerMove = (event: PointerEvent) => {
    if (this.down) return;
    const pick = this.pickAt(event);
    const id = pick ? pick.layer * NEURONS + pick.neuron : -1;
    if (id === this.hovered) return;
    this.hovered = id;
    this.placeMarkers(this.hover, id < 0 ? [] : [id]);
    this.renderer.domElement.style.cursor = pick ? "crosshair" : "";
    this.handlers.onHover(pick);
  };

  private onPointerUp = (event: PointerEvent) => {
    const down = this.down;
    this.down = null;
    if (!down) return;
    if (
      Math.hypot(event.clientX - down.x, event.clientY - down.y) > DRAG_PIXELS
    )
      return;
    const pick = this.pickAt(event);
    if (pick) this.handlers.onPick(pick);
  };

  private onPointerLeave = () => {
    this.down = null;
    this.hovered = -1;
    this.placeMarkers(this.hover, []);
    this.handlers.onHover(null);
  };
}
