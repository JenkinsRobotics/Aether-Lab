/** "One worm's life": the GPU side. Aether's standard renderer (three.js WebGPURenderer, which uses WebGL2 by
 *  itself where WebGPU is missing) draws two things: the painted field, and one batch of sprites.
 *  WorldView loads this file only when the lesson is on screen, so three.js is not in the app's first download. */
import * as THREE from "three/webgpu";
import { S } from "./life";
import type { Atlas } from "./worldArt";
import { BORDER, GROUND, WILD, paintGround, paintWild } from "./worldGround";
import { TILE } from "./worldArt";
import type { SpriteBatch, WorldAnim } from "./worldScene";

const pixelArt = (data: Uint8Array, width: number, height: number) => {
  const t = new THREE.DataTexture(data, width, height, THREE.RGBAFormat);
  t.colorSpace = THREE.SRGBColorSpace;
  t.magFilter = t.minFilter = THREE.NearestFilter;                 // chunky pixels, never blurred
  t.generateMipmaps = false; t.flipY = false;
  t.needsUpdate = true;
  return t;
};

export class WorldRenderer {
  readonly canvas: HTMLCanvasElement;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
  private readonly groundData = new Uint8Array(GROUND * GROUND * 4);
  private readonly groundTexture = pixelArt(this.groundData, GROUND, GROUND);
  private readonly wildData = new Uint8Array(WILD * WILD * 4);
  private readonly wildTexture = pixelArt(this.wildData, WILD, WILD);
  private readonly wild: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicNodeMaterial>;
  private readonly atlasTexture: THREE.DataTexture;
  private readonly ground: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicNodeMaterial>;
  private readonly sprites: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicNodeMaterial>;
  private readonly attrs: THREE.BufferAttribute[];
  private width = 0; private height = 0; private ratio = 0; private gone = false;
  /** set by the owner: the GPU device was lost and this renderer can draw no more. */
  onLost: () => void = () => {};

  /** Make a renderer and its canvas inside `host`. Rejects when neither WebGPU nor WebGL2 can be had. */
  static async create(host: HTMLElement, atlas: Atlas, batch: SpriteBatch): Promise<WorldRenderer> {
    const renderer = new THREE.WebGPURenderer({ antialias: false, alpha: true });
    try {
      await renderer.init();
      return new WorldRenderer(renderer, host, atlas, batch);
    } catch (error) {
      try { renderer.dispose(); } catch { /* nothing was made */ }
      throw error;
    }
  }

  private constructor(private readonly renderer: THREE.WebGPURenderer, host: HTMLElement, atlas: Atlas, private readonly batch: SpriteBatch) {
    renderer.setClearColor(0x000000, 0);
    renderer.onDeviceLost = () => { if (!this.gone) this.onLost(); };
    this.canvas = renderer.domElement;
    this.canvas.className = "life-world-canvas";
    this.canvas.setAttribute("aria-hidden", "true");
    host.append(this.canvas);

    const flat = { transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide, toneMapped: false };
    // the field: one quad, with v measured down from the top row of the painting
    const lo = -BORDER, hi = S + BORDER, field = new THREE.BufferGeometry();
    field.setAttribute("position", new THREE.BufferAttribute(new Float32Array([lo, hi, 0, hi, hi, 0, lo, lo, 0, hi, lo, 0]), 3));
    field.setAttribute("uv", new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), 2));
    field.setIndex([0, 2, 1, 1, 2, 3]);
    this.ground = new THREE.Mesh(field, new THREE.MeshBasicNodeMaterial({ ...flat, map: this.groundTexture }));
    this.ground.frustumCulled = false; this.ground.renderOrder = 0;

    // the land outside the hedge: one large quad of a repeating picture, so the window is filled whatever its shape
    const far = 6 * (WILD / TILE), wlo = S / 2 - far, whi = S / 2 + far, turns = 2 * far / (WILD / TILE), land = new THREE.BufferGeometry();
    land.setAttribute("position", new THREE.BufferAttribute(new Float32Array([wlo, whi, 0, whi, whi, 0, wlo, wlo, 0, whi, wlo, 0]), 3));
    land.setAttribute("uv", new THREE.BufferAttribute(new Float32Array([0, 0, turns, 0, 0, turns, turns, turns]), 2));
    land.setIndex([0, 2, 1, 1, 2, 3]);
    this.wildTexture.wrapS = this.wildTexture.wrapT = THREE.RepeatWrapping;
    this.wild = new THREE.Mesh(land, new THREE.MeshBasicNodeMaterial({ ...flat, map: this.wildTexture }));
    this.wild.frustumCulled = false; this.wild.renderOrder = -1;

    // the sprites: every quad of a frame in one draw
    this.atlasTexture = pixelArt(atlas.data, atlas.width, atlas.height);
    const quads = new THREE.BufferGeometry();
    this.attrs = [new THREE.BufferAttribute(batch.position, 3), new THREE.BufferAttribute(batch.uv, 2), new THREE.BufferAttribute(batch.color, 4)];
    for (const attr of this.attrs) attr.setUsage(THREE.DynamicDrawUsage);
    quads.setAttribute("position", this.attrs[0]); quads.setAttribute("uv", this.attrs[1]); quads.setAttribute("color", this.attrs[2]);
    quads.setIndex(new THREE.BufferAttribute(batch.index, 1));
    quads.setDrawRange(0, 0);
    this.sprites = new THREE.Mesh(quads, new THREE.MeshBasicNodeMaterial({ ...flat, map: this.atlasTexture, vertexColors: true }));
    this.sprites.frustumCulled = false; this.sprites.renderOrder = 1;
    this.scene.add(this.wild, this.ground, this.sprites);
    this.camera.position.set(S / 2, S / 2, 5);
  }

  get backendLabel(): string {
    const backend = this.renderer.backend as unknown as { isWebGPUBackend?: boolean; isWebGLBackend?: boolean };
    return backend.isWebGLBackend ? "Three.js WebGL2" : backend.isWebGPUBackend ? "Three.js WebGPU" : "Three.js";
  }

  /** paint the field of a new life. */
  setGround(seed: number) {
    paintGround(seed, this.groundData);
    this.groundTexture.needsUpdate = true;
    paintWild(seed, this.wildData);
    this.wildTexture.needsUpdate = true;
  }

  /** match the canvas to its box and to the screen's pixel density. Returns width over height. */
  resize(width: number, height: number, ratio: number): number {
    const w = Math.max(1, Math.floor(width)), h = Math.max(1, Math.floor(height)), r = Math.min(Math.max(ratio || 1, 1), 3);
    if (w !== this.width || h !== this.height || r !== this.ratio) {
      this.width = w; this.height = h; this.ratio = r;
      this.renderer.setPixelRatio(r);
      this.renderer.setSize(w, h, false);
    }
    return w / h;
  }

  /** draw one frame: the batch as filled by `anim.draw`, seen by `anim`'s camera. */
  render(anim: WorldAnim) {
    if (this.gone) return;
    const cam = this.camera, n = this.batch.count;
    cam.left = -anim.halfW; cam.right = anim.halfW; cam.top = anim.halfH; cam.bottom = -anim.halfH;
    cam.position.x = anim.camX; cam.position.y = anim.camY;
    cam.updateProjectionMatrix();
    if (n > 0) for (const attr of this.attrs) {                    // send only the quads in use
      attr.clearUpdateRanges(); attr.addUpdateRange(0, n * 4 * attr.itemSize);
      attr.needsUpdate = true;
    }
    this.sprites.geometry.setDrawRange(0, n * 6);
    this.sprites.visible = n > 0;
    this.renderer.render(this.scene, cam);
  }

  dispose() {
    if (this.gone) return;
    this.gone = true;
    this.scene.remove(this.wild, this.ground, this.sprites);
    for (const mesh of [this.wild, this.ground, this.sprites]) { mesh.geometry.dispose(); mesh.material.dispose(); }
    this.groundTexture.dispose(); this.wildTexture.dispose(); this.atlasTexture.dispose();
    try { this.renderer.dispose(); } catch { /* a lost device cannot be disposed twice */ }
    this.canvas.remove();
  }
}
