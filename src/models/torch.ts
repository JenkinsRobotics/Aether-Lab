/**
 * PyTorch .pt / .pth (torch.save since 1.6, and TorchScript): a zip holding data.pkl, a Python pickle.
 * Unpickling normally runs code, so this reads the pickle with a tiny interpreter that only records
 * names and values: a class or function in the file is never called, it just becomes a label.
 */
import { fromTensors, network, type Layer, type Network, type Tensor } from "./network";

type Obj = { cls: string; args: unknown[]; state?: unknown; items: Map<unknown, unknown> };
type Ref = { global: string };
type TensorRef = { tensor: true; shape: number[]; dtype: string };
const utf8 = new TextDecoder();
const STORAGE: Record<string, string> = { Float: "float32", Double: "float64", Half: "float16", BFloat16: "bfloat16", Long: "int64", Int: "int32", Short: "int16", Char: "int8", Byte: "uint8", Bool: "bool" };

/** The pickle inside a torch.save zip. Entries are stored uncompressed. */
function dataPickle(file: Uint8Array): Uint8Array {
  const v = new DataView(file.buffer, file.byteOffset, file.byteLength);
  let end = -1;
  for (let p = file.length - 22; p >= Math.max(0, file.length - 65557); p--) if (v.getUint32(p, true) === 0x06054b50) { end = p; break; }
  if (end < 0) throw new Error("This .pt file isn't a zip archive. Files saved before PyTorch 1.6 aren't supported; re-save it with torch.save.");
  // ponytail: no zip64, so archives over 4 GB fail here; read the zip64 end record if big checkpoints matter.
  let p = v.getUint32(end + 16, true);
  for (let i = v.getUint16(end + 10, true); i > 0; i--) {
    const nameLen = v.getUint16(p + 28, true), name = utf8.decode(file.subarray(p + 46, p + 46 + nameLen));
    if (name.endsWith("data.pkl")) {
      if (v.getUint16(p + 10, true) !== 0) throw new Error("data.pkl is compressed; PyTorch never writes it that way.");
      const local = v.getUint32(p + 42, true), start = local + 30 + v.getUint16(local + 26, true) + v.getUint16(local + 28, true);
      return file.subarray(start, start + v.getUint32(p + 20, true));
    }
    p += 46 + nameLen + v.getUint16(p + 30, true) + v.getUint16(p + 32, true);
  }
  throw new Error("No data.pkl in this archive, so it isn't a PyTorch save file.");
}

function call(fn: unknown, args: unknown[]): unknown {
  const name = (fn as Ref).global;
  if (name === "torch._utils._rebuild_tensor_v2" || name === "torch._utils._rebuild_tensor") {
    const storage = args[0] as { dtype: string };
    return { tensor: true, shape: args[2] as number[], dtype: storage?.dtype ?? "?" } satisfies TensorRef;
  }
  if (name === "torch._utils._rebuild_parameter" || name === "torch._utils._rebuild_parameter_with_state") return args[0];
  if (name === "collections.OrderedDict" || name === "builtins.dict" || name === "__builtin__.dict") return new Map();
  return { cls: name, args, items: new Map() } satisfies Obj;
}

/** Interpret the pickle's data opcodes. Anything else is refused. */
export function unpickle(b: Uint8Array): unknown {
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength), memo = new Map<number, unknown>();
  let stack: unknown[] = [], marks: unknown[][] = [], p = 0;
  const pop = () => stack.pop(), top = () => stack[stack.length - 1];
  const mark = () => { const items = stack; stack = marks.pop()!; return items; };
  const str = (n: number) => { const s = utf8.decode(b.subarray(p, p + n)); p += n; return s; };
  const line = () => { const e = b.indexOf(10, p), s = utf8.decode(b.subarray(p, e)); p = e + 1; return s; };
  const set = (target: unknown, k: unknown, val: unknown) => { if (target instanceof Map) target.set(k, val); else (target as Obj).items.set(k, val); };
  for (;;) {
    const op = b[p++];
    switch (op) {
      case 0x80: p++; break;                                     // PROTO
      case 0x95: p += 8; break;                                  // FRAME
      case 0x2e: return pop();                                   // STOP
      case 0x63: { const m = line(); stack.push({ global: `${m}.${line()}` }); break; } // GLOBAL
      case 0x93: { const n = pop(), m = pop(); stack.push({ global: `${m}.${n}` }); break; } // STACK_GLOBAL
      case 0x71: memo.set(b[p++], top()); break;                 // BINPUT
      case 0x72: memo.set(v.getUint32(p, true), top()); p += 4; break;
      case 0x94: memo.set(memo.size, top()); break;              // MEMOIZE
      case 0x68: stack.push(memo.get(b[p++])); break;            // BINGET
      case 0x6a: stack.push(memo.get(v.getUint32(p, true))); p += 4; break;
      case 0x28: marks.push(stack); stack = []; break;           // MARK
      case 0x7d: stack.push(new Map()); break;                   // EMPTY_DICT
      case 0x5d: stack.push([]); break;                          // EMPTY_LIST
      case 0x29: stack.push([]); break;                          // EMPTY_TUPLE
      case 0x8f: stack.push([]); break;                          // EMPTY_SET
      case 0x74: { const t = mark(); stack.push(t); break; }                     // TUPLE
      case 0x6c: { const t = mark(); stack.push(t); break; }                     // LIST
      case 0x64: { const items = mark(), d = new Map(); for (let i = 0; i < items.length; i += 2) d.set(items[i], items[i + 1]); stack.push(d); break; } // DICT
      case 0x85: stack.push([pop()]); break;                     // TUPLE1
      case 0x86: { const y = pop(), x = pop(); stack.push([x, y]); break; }
      case 0x87: { const z = pop(), y = pop(), x = pop(); stack.push([x, y, z]); break; }
      case 0x73: { const val = pop(), k = pop(); set(top(), k, val); break; } // SETITEM
      case 0x75: { const items = mark(); for (let i = 0; i < items.length; i += 2) set(top(), items[i], items[i + 1]); break; } // SETITEMS
      case 0x61: { const val = pop(); (top() as unknown[]).push?.(val); break; } // APPEND
      case 0x65: case 0x90: { const items = mark(); (top() as unknown[]).push?.(...items); break; } // APPENDS, ADDITEMS
      case 0x4a: stack.push(v.getInt32(p, true)); p += 4; break; // BININT
      case 0x4b: stack.push(b[p++]); break;                      // BININT1
      case 0x4d: stack.push(v.getUint16(p, true)); p += 2; break; // BININT2
      case 0x8a: { const n = b[p++]; let r = 0; for (let i = n - 1; i >= 0; i--) r = r * 256 + b[p + i]; if (n && b[p + n - 1] & 0x80) r -= 2 ** (8 * n); p += n; stack.push(r); break; } // LONG1
      case 0x47: stack.push(v.getFloat64(p)); p += 8; break;     // BINFLOAT
      case 0x58: { const n = v.getUint32(p, true); p += 4; stack.push(str(n)); break; } // BINUNICODE
      case 0x8c: { const n = b[p++]; stack.push(str(n)); break; } // SHORT_BINUNICODE
      case 0x8d: { const n = Number(v.getBigUint64(p, true)); p += 8; stack.push(str(n)); break; }
      case 0x42: { const n = v.getUint32(p, true); p += 4 + n; stack.push(null); break; } // BINBYTES (contents unused)
      case 0x43: { const n = b[p++]; p += n; stack.push(null); break; } // SHORT_BINBYTES
      case 0x4e: stack.push(null); break;                        // NONE
      case 0x88: stack.push(true); break;                        // NEWTRUE
      case 0x89: stack.push(false); break;                       // NEWFALSE
      case 0x52: { const args = pop() as unknown[], fn = pop(); stack.push(call(fn, args)); break; } // REDUCE
      case 0x81: { const args = pop() as unknown[], cls = pop() as Ref; stack.push({ cls: cls.global, args, items: new Map() } satisfies Obj); break; } // NEWOBJ
      case 0x92: { pop(); const args = pop() as unknown[], cls = pop() as Ref; stack.push({ cls: cls.global, args, items: new Map() } satisfies Obj); break; } // NEWOBJ_EX
      case 0x62: { const state = pop(), obj = top(); if (obj && typeof obj === "object" && !(obj instanceof Map) && !Array.isArray(obj)) (obj as Obj).state = state; break; } // BUILD
      case 0x51: { const pid = pop() as unknown[]; const kind = (pid[1] as Ref)?.global ?? ""; // BINPERSID: ('storage', torch.FloatStorage, key, location, numel)
        stack.push({ dtype: STORAGE[kind.replace(/^torch\./, "").replace(/Storage$/, "")] ?? "?" }); break; }
      default: throw new Error(`Unsupported pickle instruction 0x${op?.toString(16)} at byte ${p - 1}.`);
    }
  }
}

const isTensor = (x: unknown): x is TensorRef => !!x && typeof x === "object" && (x as TensorRef).tensor === true;
const short = (cls: string) => cls.slice(cls.lastIndexOf(".") + 1);

/** Every tensor reachable from the pickled value, named by its path. */
function tensors(x: unknown, path: string, out: Tensor[], seen = new Set<unknown>()) {
  if (!x || typeof x !== "object" || seen.has(x)) return out;
  seen.add(x);
  const at = (k: unknown) => (path ? `${path}.${String(k)}` : String(k));
  if (isTensor(x)) out.push({ name: path, shape: x.shape, dtype: x.dtype });
  else if (x instanceof Map) x.forEach((val, k) => tensors(val, at(k), out, seen));
  else if (Array.isArray(x)) x.forEach((val, i) => tensors(val, at(i), out, seen));
  else { const o = x as Obj; tensors(o.state, path, out, seen); o.items.forEach((val, k) => tensors(val, at(k), out, seen)); }
  return out;
}

/** A whole nn.Module saved with torch.save(model): walk _modules so activations and class names show too. */
function modules(o: Obj, prefix: string, out: Layer[]) {
  const state = o.state instanceof Map ? o.state : new Map(), children = state.get("_modules");
  const own = [...tensors(state.get("_parameters"), prefix, []), ...tensors(state.get("_buffers"), prefix, [])];
  if (!(children instanceof Map) || !children.size) return out.push({ name: prefix || short(o.cls), op: short(o.cls), params: own });
  if (own.length) out.push({ name: prefix, op: short(o.cls), params: own });
  children.forEach((child, name) => { if (child && typeof child === "object" && "cls" in child) modules(child as Obj, prefix ? `${prefix}.${name}` : String(name), out); });
}

export function readTorch(file: Uint8Array): Network {
  const root = unpickle(dataPickle(file));
  const state = root && typeof root === "object" && "state" in root ? (root as Obj).state : null;
  if (state instanceof Map && state.has("_modules")) {
    const layers: Layer[] = [];
    modules(root as Obj, "", layers);
    return network("PyTorch module", layers, { producer: short((root as Obj).cls) });
  }
  const found = tensors(root, "", []);
  if (!found.length) throw new Error("No tensors found in this PyTorch file.");
  return fromTensors("PyTorch weights", found);
}

/** safetensors: 8-byte little-endian header length, then a JSON header listing every tensor. */
export function readSafetensors(file: Uint8Array): Network {
  const n = Number(new DataView(file.buffer, file.byteOffset, 8).getBigUint64(0, true));
  if (n <= 0 || n > file.length - 8) throw new Error("This is not a safetensors file (bad header length).");
  const header: Record<string, { dtype: string; shape: number[] }> = JSON.parse(utf8.decode(file.subarray(8, 8 + n)));
  const net = fromTensors("safetensors", Object.entries(header).filter(([k]) => k !== "__metadata__")
    .map(([name, t]) => ({ name, shape: t.shape, dtype: t.dtype.toLowerCase() })));
  return net;
}
