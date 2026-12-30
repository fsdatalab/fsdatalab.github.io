/*
 * Interactive Speed-of-Light calculator for chains of AI-powered filters.
 *
 * Implements the cost model of "How to Cost Your AI-Powered Filters"
 * (Sections 3-5) on an NVIDIA H100 SXM, for Qwen3-4B (FP8 weights, BF16
 * attention and KV) and for the hybrid Qwen3.5 models, whose Gated DeltaNet
 * layers are priced as in Quail's quail/cost/dense_decoder_cost.py.
 */
(function (root) {
  'use strict';

  // ── Hardware (Table 1) and models ──────────────────────────────────────
  const HW = {
    pi8: 1.979e15, // FLOP/s, FP8 GEMMs
    pi16: 989.5e12, // FLOP/s, BF16 attention
    pi32: 67e12, // FLOP/s, FP32 on the CUDA cores (convolutions)
    beta: 3.35e12, // bytes/s, HBM bandwidth
    capacity: 80e9, // bytes, HBM capacity
  };
  // Qwen3-4B is the dense model of Table 2. The Qwen3.5 models are hybrids,
  // with Quail's specs (quail/specs/qwen3_5_*.py): every fourth layer is full
  // attention and the other three are Gated DeltaNet, which keep a fixed-size
  // state per sequence instead of KV. Their query projection also emits an
  // output gate as wide as the query.
  const MODELS = {
    'qwen3-4b-fp8': {
      label: 'Qwen3-4B-fp8',
      layers: 36,
      attnLayers: 36,
      dModel: 2560,
      nHeads: 32,
      nKv: 8,
      dHead: 128,
      dMlp: 9728,
      bw: 1, // bytes per weight (FP8)
      bkv: 2, // bytes per KV element (BF16)
      // Section 4.1 / Table 4: resident weights include embeddings and FP8 scales.
      residentBytes: 4.5e9,
    },
    'qwen3.5-4b-fp8': {
      label: 'Qwen3.5-4B-fp8',
      hybrid: true,
      layers: 32,
      attnLayers: 8,
      dModel: 2560,
      nHeads: 16,
      nKv: 4,
      dHead: 256,
      dMlp: 9216,
      bw: 1,
      bkv: 2,
      outputGate: true,
      gdnLayers: 24,
      gdnKeyHeads: 16,
      gdnValueHeads: 32,
      gdnKeyDim: 128,
      gdnValueDim: 128,
      gdnBw: 2, // the FP8 checkpoint keeps its Gated DeltaNet projections in BF16
      convWidth: 4,
      residentBytes: 6_023_951_872, // vLLM's loaded weights
    },
    'qwen3.5-27b-fp8': {
      label: 'Qwen3.5-27B-fp8',
      hybrid: true,
      layers: 64,
      attnLayers: 16,
      dModel: 5120,
      nHeads: 24,
      nKv: 4,
      dHead: 256,
      dMlp: 17408,
      bw: 1,
      bkv: 2,
      outputGate: true,
      gdnLayers: 48,
      gdnKeyHeads: 16,
      gdnValueHeads: 48,
      gdnKeyDim: 128,
      gdnValueDim: 128,
      gdnBw: 1,
      convWidth: 4,
      residentBytes: 29_638_887_936,
    },
  };
  const DEFAULT_MODEL = 'qwen3-4b-fp8';
  const USABLE_HBM_BYTES = 0.95 * HW.capacity;
  const GDN_CHUNK = 64; // tokens per chunk of the chunked gated delta rule
  const GDN_STATE_ELEMENT_BYTES = 4; // FP32 recurrent state
  const CONV_STATE_ELEMENT_BYTES = 2; // BF16 convolution columns

  function roof(compute, memory) {
    return { compute, memory, t: Math.max(compute, memory), bound: memory > compute ? 'memory' : 'compute' };
  }
  const ZERO = roof(0, 0);

  // Build the cost model (Sections 3-5) for one model on the H100.
  function costModel(LLM) {
    const qWidth = LLM.outputGate ? 2 : 1;
    const P_PROJ = LLM.attnLayers * LLM.dModel * LLM.dHead * ((qWidth + 1) * LLM.nHeads + 2 * LLM.nKv);
    const P_MLP = 3 * LLM.layers * LLM.dModel * LLM.dMlp;
    const ATTN_FLOPS_PER_CMP = 4 * LLM.nHeads * LLM.dHead * LLM.attnLayers;
    const B_KV = 2 * LLM.bkv * LLM.attnLayers * LLM.nKv * LLM.dHead; // bytes/token
    // Rows x widest projection must stay under the int32 offset limit.
    const CHUNK = Math.floor((Math.pow(2, 31) - 1) / Math.max(2 * LLM.dMlp, (LLM.nHeads + 2 * LLM.nKv) * LLM.dHead));
    const ACTIVATION_BYTES = 2 * CHUNK * 32 * LLM.dModel;

    // Gated DeltaNet layers (zero for a dense model). Per layer, the
    // projections are q, k, v, the z gate, the two per-head gates, and the
    // output; the chunked delta rule costs 6CK + 4CV + 6KV + 2C^2/3 FLOPs per
    // token and value head; the depthwise convolution over q, k, and v costs
    // one multiply-add per channel and tap; and a sequence's state is one
    // K x V FP32 matrix per value head plus the last convWidth - 1 inputs.
    const G = LLM.gdnLayers || 0;
    const kw = (LLM.gdnKeyHeads || 0) * (LLM.gdnKeyDim || 0);
    const vw = (LLM.gdnValueHeads || 0) * (LLM.gdnValueDim || 0);
    const convChannels = 2 * kw + vw;
    const P_GDN = G * (LLM.dModel * (2 * kw + 2 * vw + 2 * (LLM.gdnValueHeads || 0)) + vw * LLM.dModel);
    const GDN_FLOPS_PER_TOKEN = G
      ? G * LLM.gdnValueHeads * (6 * GDN_CHUNK * LLM.gdnKeyDim + 4 * GDN_CHUNK * LLM.gdnValueDim
        + 6 * LLM.gdnKeyDim * LLM.gdnValueDim + (2 * GDN_CHUNK * GDN_CHUNK) / 3)
      : 0;
    const CONV_FLOPS_PER_TOKEN = 2 * (LLM.convWidth || 0) * G * convChannels;
    const B_STATE = G
      ? G * (LLM.gdnValueHeads * LLM.gdnValueDim * LLM.gdnKeyDim * GDN_STATE_ELEMENT_BYTES
        + convChannels * (LLM.convWidth - 1) * CONV_STATE_ELEMENT_BYTES)
      : 0; // bytes per sequence checkpoint
    // Gated DeltaNet projections stored at the weight precision are priced
    // with the other projections; BF16 ones are their own component.
    const gdnSeparate = G > 0 && LLM.gdnBw !== LLM.bw;
    const P_PROJ_ALL = P_PROJ + (gdnSeparate ? 0 : P_GDN);

    // Latency of one forward-pass stage that processes n tokens, makes A
    // attention comparisons, writes W / reads R KV tokens, and writes SW /
    // reads SR state checkpoints (Sections 3.2-3.5).
    function stageTimes(n, A, W, R, SW, SR) {
      if (n <= 0) return { proj: ZERO, attn: ZERO, mlp: ZERO, lin: ZERO, total: 0, passes: 0 };
      const K = Math.ceil(n / CHUNK);
      let proj = roof((2 * P_PROJ_ALL * n) / HW.pi8, (LLM.bw * P_PROJ_ALL * K) / HW.beta);
      if (gdnSeparate) {
        const g = roof((2 * P_GDN * n) / HW.pi16, (LLM.gdnBw * P_GDN * K) / HW.beta);
        proj = { compute: proj.compute + g.compute, memory: proj.memory + g.memory, t: proj.t + g.t, bound: g.t > proj.t ? g.bound : proj.bound };
      }
      const mlp = roof((2 * P_MLP * n) / HW.pi8, (LLM.bw * P_MLP * K) / HW.beta);
      const attn = roof((ATTN_FLOPS_PER_CMP * A) / HW.pi16, (B_KV * (W + R)) / HW.beta);
      // Linear-attention work: the delta rule and convolution are compute
      // only, and the state checkpoints are memory only, each its own roofline.
      let lin = ZERO;
      if (G) {
        const core = (GDN_FLOPS_PER_TOKEN * n) / HW.pi16;
        const conv = (CONV_FLOPS_PER_TOKEN * n) / HW.pi32;
        const state = (B_STATE * ((SW || 0) + (SR || 0))) / HW.beta;
        lin = { compute: core + conv, memory: state, t: core + conv + state, bound: state > core + conv ? 'memory' : 'compute' };
      }
      return { proj, attn, mlp, lin, total: proj.t + attn.t + mlp.t + lin.t, passes: K };
    }

    // Allocation-free total SoL time for a fixed order (used by allOrders).
    function orderTotal(order, cfg) {
      const N = cfg.N;
      const p = cfg.qpre + cfg.len;
      let expected = N;
      let nTot = 0, ATot = 0, WTot = 0, RTot = 0, SWTot = 0, SRTot = 0;
      for (let j = 0; j < order.length; j++) {
        const f = order[j];
        const q = f.q;
        if (j === 0) {
          const r = p + q;
          const n = N * r;
          nTot += n;
          ATot += (N * r * (r + 1)) / 2;
          WTot += n;
          SWTot += N;
        } else {
          const n = expected * q;
          nTot += n;
          ATot += expected * (q * p + (q * (q + 1)) / 2);
          WTot += n;
          RTot += expected * p;
          SRTot += expected;
        }
        expected *= f.s;
      }
      if (nTot <= 0) return 0;
      const K = Math.ceil(nTot / CHUNK);
      let projT = Math.max((2 * P_PROJ_ALL * nTot) / HW.pi8, (LLM.bw * P_PROJ_ALL * K) / HW.beta);
      if (gdnSeparate) {
        projT += Math.max((2 * P_GDN * nTot) / HW.pi16, (LLM.gdnBw * P_GDN * K) / HW.beta);
      }
      const mlpT = Math.max((2 * P_MLP * nTot) / HW.pi8, (LLM.bw * P_MLP * K) / HW.beta);
      const attnT = Math.max((ATTN_FLOPS_PER_CMP * ATot) / HW.pi16, (B_KV * (WTot + RTot)) / HW.beta);
      const linT = G
        ? (GDN_FLOPS_PER_TOKEN * nTot) / HW.pi16 + (CONV_FLOPS_PER_TOKEN * nTot) / HW.pi32 + (B_STATE * (SWTot + SRTot)) / HW.beta
        : 0;
      return projT + attnT + mlpT + linT;
    }

    // Per-document ask / scan cost used for ranking (Section 5.1): projections,
    // MLP, and linear-attention arithmetic at their compute time, attention at
    // max(compute, KV traffic), and a hybrid's state checkpoint at its memory
    // time (a scan writes one, an ask reads one).
    function docCosts(p, q) {
      const perToken =
        (2 * P_PROJ_ALL) / HW.pi8 + (gdnSeparate ? (2 * P_GDN) / HW.pi16 : 0) +
        (2 * P_MLP) / HW.pi8 + GDN_FLOPS_PER_TOKEN / HW.pi16 + CONV_FLOPS_PER_TOKEN / HW.pi32;
      const cost = (n, A, kvTokens) =>
        perToken * n + Math.max((ATTN_FLOPS_PER_CMP * A) / HW.pi16, (B_KV * kvTokens) / HW.beta) + B_STATE / HW.beta;
      const r = p + q;
      return {
        ask: cost(q, q * p + (q * (q + 1)) / 2, p + q),
        scan: cost(r, (r * (r + 1)) / 2, r),
      };
    }

    // Stage-by-stage work of a fixed order (Section 4.2, Table 7), and its
    // Speed-of-Light: Quail sums each stage's tokens, attention comparisons,
    // and KV traffic first, then applies the roofline once per component to
    // the totals (Section 5.2, Table 8) rather than adding each stage's own
    // roofline latency. Per-stage times are still kept for the breakdown
    // table to show each filter's arithmetic and memory bottlenecks.
    function evaluateOrder(order, cfg) {
      const { N, len, qpre } = cfg;
      const p = qpre + len;
      const stages = [];
      let expected = N;
      let nTot = 0, ATot = 0, WTot = 0, RTot = 0, SWTot = 0, SRTot = 0;
      order.forEach((f, j) => {
        const q = f.q;
        let docsIn, n, A, W, R, SW, SR;
        if (j === 0) {
          const r = p + q;
          docsIn = N;
          n = N * r;
          A = (N * r * (r + 1)) / 2;
          W = n;
          R = 0;
          SW = N;
          SR = 0;
        } else {
          docsIn = expected;
          n = docsIn * q;
          A = docsIn * (q * p + (q * (q + 1)) / 2);
          W = n;
          R = docsIn * p;
          SW = 0;
          SR = docsIn;
        }
        stages.push(Object.assign({ filter: f, docsIn, n, A, W, R }, stageTimes(n, A, W, R, SW, SR)));
        nTot += n;
        ATot += A;
        WTot += W;
        RTot += R;
        SWTot += SW;
        SRTot += SR;
        expected *= f.s;
      });
      const chain = stageTimes(nTot, ATot, WTot, RTot, SWTot, SRTot);
      return {
        stages,
        proj: chain.proj.t,
        attn: chain.attn.t,
        mlp: chain.mlp.t,
        lin: chain.lin.t,
        total: chain.total,
      };
    }

    function kvBatching(cfg) {
      const p = cfg.qpre + cfg.len;
      const perDoc = B_KV * p + B_STATE;
      const free = USABLE_HBM_BYTES - LLM.residentBytes - ACTIVATION_BYTES;
      const perBatch = Math.floor(free / perDoc);
      return {
        perDocBytes: perDoc,
        freeBytes: free,
        perBatch,
        batches: perBatch > 0 ? Math.ceil(cfg.N / perBatch) : Infinity,
      };
    }

    // filters: [{name, s, q}] in the order the user entered them.
    function solve(cfg, filterInputs) {
      const p = cfg.qpre + cfg.len;
      const filters = filterInputs.map((f, index) => {
        const { ask, scan } = docCosts(p, f.q);
        return Object.assign({}, f, {
          index,
          ask,
          scan,
          rank: f.s >= 1 ? Infinity : ask / (1 - f.s),
        });
      });
      const { ranked, candidates, best } = chooseOrder(filters, cfg.N);
      return {
        filters,
        ranked,
        candidates,
        best,
        optimal: evaluateOrder(best.order, cfg),
        entered: evaluateOrder(filters, cfg),
        kv: kvBatching(cfg),
      };
    }

    // Exact SoL of every ordering (only sensible for a handful of filters).
    function allOrders(filters, cfg) {
      const idxPerms = permIndices(filters.length);
      const out = new Array(idxPerms.length);
      const buf = new Array(filters.length);
      for (let i = 0; i < idxPerms.length; i++) {
        const idx = idxPerms[i];
        const order = new Array(idx.length);
        for (let k = 0; k < idx.length; k++) {
          const item = filters[idx[k]];
          order[k] = item;
          buf[k] = item;
        }
        out[i] = { order, total: orderTotal(buf, cfg) };
      }
      return out;
    }

    return { LLM, P_PROJ, P_GDN, P_MLP, B_KV, B_STATE, CHUNK, stageTimes, docCosts, evaluateOrder, kvBatching, solve, allOrders };
  }

  // S(pi) = N scan_{pi1} + sum_{j>=2} ask_{pi_j} N prod_{k<j} s_{pi_k}  (Section 4.2)
  function orderCost(order, N) {
    let total = N * order[0].scan;
    let docs = N * order[0].s;
    for (let j = 1; j < order.length; j++) {
      total += order[j].ask * docs;
      docs *= order[j].s;
    }
    return total;
  }

  // Sort by rank, then try each filter as the first one (Section 4.3).
  function chooseOrder(filters, N) {
    const ranked = filters.slice().sort((a, b) => a.rank - b.rank || a.index - b.index);
    const candidates = filters.map((f) => {
      const order = [f].concat(ranked.filter((g) => g !== f));
      return { first: f, order, cost: orderCost(order, N) };
    });
    let best = candidates[0];
    for (const c of candidates) {
      const rankPos = (x) => ranked.indexOf(x.first);
      if (c.cost < best.cost - 1e-15 || (Math.abs(c.cost - best.cost) <= 1e-15 && rankPos(c) < rankPos(best))) best = c;
    }
    return { ranked, candidates, best };
  }

  const PERM_INDEX_CACHE = {};
  function permIndices(n) {
    if (PERM_INDEX_CACHE[n]) return PERM_INDEX_CACHE[n];
    const base = [];
    for (let i = 0; i < n; i++) base.push(i);
    PERM_INDEX_CACHE[n] = permutations(base);
    return PERM_INDEX_CACHE[n];
  }

  function permutations(items) {
    if (items.length <= 1) return [items.slice()];
    const out = [];
    items.forEach((x, i) => {
      permutations(items.slice(0, i).concat(items.slice(i + 1))).forEach((rest) => out.push([x].concat(rest)));
    });
    return out;
  }

  const COST_MODELS = {};
  Object.keys(MODELS).forEach((k) => (COST_MODELS[k] = costModel(MODELS[k])));

  // The default (Qwen3-4B) model's functions stay at the top level.
  const model = Object.assign({ HW, MODELS, COST_MODELS, costModel, permutations, orderCost, chooseOrder }, COST_MODELS[DEFAULT_MODEL]);

  if (typeof module === 'object' && module.exports) module.exports = model;
  root.FilterChainModel = model;

  // ── Playground UI ──────────────────────────────────────────────────────
  if (typeof document === 'undefined') return;

  const SVG_NS = 'http://www.w3.org/2000/svg';
  const MAX_FILTERS = 8;
  const MAX_BRUTE_FORCE = 6; // 720 orderings
  // One accent per filter so a row can be followed into the optimal order.
  const COLORS = ['#C41230', '#555555', '#8B2332', '#777777', '#A6192E', '#444444', '#9B555F', '#666666'];
  // The three IMDB predicates from the post's worked example (Section 5),
  // plus a blank slot for a custom filter.
  const PRESETS = [
    { name: 'mentions a positive aspect', s: '0.4856', q: '51' },
    { name: 'discusses the ending', s: '0.2273', q: '45' },
    { name: 'mentions a named actor', s: '0.6123', q: '49' },
    { name: 'custom', s: '0.5', q: '45', custom: true },
  ];
  // The playground's only scenario: the IMDB conjunction of Section 5,
  // entered in the reverse of the order it was written in (F3, F2, F1),
  // so the ranked-order fix in the "Optimal order" lane is visible at load.
  const DEFAULT_WORK = { N: '5000', len: '298.8466', qpre: '2' };
  const DEFAULT_FILTERS = [
    ['mentions a named actor', '0.6123', '49'],
    ['discusses the ending', '0.2273', '45'],
    ['mentions a positive aspect', '0.4856', '51'],
  ];

  const esc = (s) =>
    String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);

  function fmtTime(s) {
    if (s < 0) return '\u2212' + fmtTime(-s);
    if (s >= 1) return s.toFixed(2) + ' s';
    if (s >= 1e-3) return (s * 1e3).toFixed(2) + ' ms';
    return (s * 1e6).toFixed(1) + ' µs';
  }
  const fmtMs = (s) => (s * 1e3).toFixed(3);
  const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
  const ordinal = (n) => n + (['th', 'st', 'nd', 'rd'][(n % 100 > 10 && n % 100 < 14) || n % 10 > 3 ? 0 : n % 10] || 'th');
  const reduceMotion = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const orderKey = (order) => order.map((f) => f.id).join('-');
  const orderAttr = (order) => order.map((f) => f.id).join(',');

  function newFilter(state, name, s, q, custom) {
    const id = state.nextId++;
    return { id, name: custom ? 'Filter ' + id : name, s, q, color: COLORS[(id - 1) % COLORS.length] };
  }

  function defaultState() {
    const state = Object.assign({ nextId: 1, filters: [], model: DEFAULT_MODEL }, DEFAULT_WORK);
    DEFAULT_FILTERS.forEach((f) => state.filters.push(newFilter(state, f[0], f[1], f[2])));
    return state;
  }

  function paintRange(range) {
    const lo = Number(range.min);
    const hi = Number(range.max);
    const pct = hi > lo ? Math.min(100, Math.max(0, ((Number(range.value) - lo) / (hi - lo)) * 100)) : 0;
    range.style.setProperty('--p', pct + '%');
  }

  function rowHTML(f, idx, total) {
    return (
      '<li class="pg-row" data-id="' + f.id + '" style="--c:' + f.color + '">' +
      '<span class="pg-handle" title="Drag to reorder"><span class="pg-grip" aria-hidden="true"></span><span class="pg-badge">' + (idx + 1) + '</span></span>' +
      '<input class="pg-name" type="text" data-field="name" value="' + esc(f.name) + '" maxlength="60" autocomplete="off" aria-label="Predicate">' +
      '<div class="pg-s" data-pair><input class="pg-range" type="range" min="0" max="1" step="0.005" value="' + esc(f.s) + '" aria-label="Selectivity">' +
      '<input class="pg-num" type="number" inputmode="decimal" min="0" max="1" step="any" data-field="s" value="' + esc(f.s) + '" aria-label="Selectivity value"></div>' +
      '<input class="pg-num pg-q" type="number" inputmode="numeric" min="1" step="1" data-field="q" value="' + esc(f.q) + '" aria-label="Instruction length in tokens">' +
      '<div class="pg-io"><span data-io></span><span class="pg-io-bar"><i class="pg-io-in"></i><i class="pg-io-out"></i></span></div>' +
      '<span class="pg-tools">' +
      '<button type="button" class="pg-icon" data-move="-1" aria-label="Move earlier"' + (idx === 0 ? ' disabled' : '') + '>&lsaquo;</button>' +
      '<button type="button" class="pg-icon" data-move="1" aria-label="Move later"' + (idx === total - 1 ? ' disabled' : '') + '>&rsaquo;</button>' +
      '<button type="button" class="pg-icon pg-remove" data-remove="1" aria-label="Remove filter"' + (total === 1 ? ' disabled' : '') + '>&times;</button>' +
      '</span></li>'
    );
  }

  function presetHTML(p, i) {
    return (
      '<li class="pg-preset' + (p.custom ? ' is-custom' : '') + '" data-preset="' + i + '" tabindex="0" role="button" aria-label="Add ' + esc(p.name) + '">' +
      (p.custom ? '+ ' : '<span class="pg-grip" aria-hidden="true"></span>') + esc(p.name) + '</li>'
    );
  }

  function field(label, attrs) {
    return '<label class="pg-field"><span>' + label + '</span><input class="pg-num" type="number" inputmode="decimal" step="any" ' + attrs + '></label>';
  }

  const subtitle = (key) => esc(MODELS[key].label) + ' on H100, IMDB conjunction (Section 5)';

  // Visuals sit above controls so mobile readers never reach over or obscure
  // the chart and SoL estimates while adjusting filters.
  function skeleton(state) {
    return (
      '<div class="pg-bar"><span class="pg-title">Filter Playground <span class="pg-sub">' + subtitle(state.model) + '</span></span></div>' +
      '<div class="pg-body">' +
      '<div class="pg-results">' +
        '<div class="pg-error" data-out="err" hidden role="alert"></div>' +
        '<div data-out="visuals">' +
          '<div class="pg-label-row"><span class="pg-h">Ordering rule</span></div>' +
          '<ol class="pg-chain pg-chain-stable" data-out="chain"></ol>' +
          '<div class="pg-tiles">' +
            '<div class="pg-tile pg-tile-main"><span class="pg-tile-label">SoL estimate, ordering rule</span><span class="pg-tile-value" data-out="opt"></span></div>' +
            '<div class="pg-tile"><span class="pg-tile-label">SoL estimate, your order</span><span class="pg-tile-value" data-out="ent"></span>' +
            '<span class="pg-verdict" data-out="verdict" aria-live="polite"></span></div>' +
          '</div>' +
          '<div class="pg-plot" data-out="plot-wrap">' +
            '<div class="pg-plot-head"><span class="pg-h-small" data-out="plot-title"></span>' +
            '<span class="pg-keys"><span><i class="pg-key pg-key-yours"></i>yours</span><span><i class="pg-key pg-key-rule"></i>rule</span>' +
            '<span data-out="best-key" hidden><i class="pg-key pg-key-best"></i>best</span></span></div>' +
            '<svg class="pg-plot-svg pg-plot-order" viewBox="0 0 640 88" role="group" aria-label="Latency of every ordering of the chain">' +
              '<line x1="14" y1="60" x2="626" y2="60" class="pg-axis"/>' +
              '<g data-out="dots"></g>' +
              '<circle cx="-20" cy="-20" r="6.5" class="pg-dot-yours" aria-hidden="true" pointer-events="none"/>' +
              '<text x="14" y="76" class="pg-axis-label" data-out="lo"></text>' +
              '<text x="626" y="76" text-anchor="end" class="pg-axis-label" data-out="hi"></text>' +
            '</svg>' +
            '<div class="pg-plot-msg" data-out="plot-msg"></div>' +
          '</div>' +
        '</div>' +
      '</div>' +
      '<div class="pg-controls-bar">' +
        '<span class="pg-h">Your filter order</span>' +
        '<div class="pg-bar-actions">' +
          '<select class="pg-select" data-model aria-label="Model">' +
          Object.keys(MODELS).map((k) => '<option value="' + k + '"' + (k === state.model ? ' selected' : '') + '>' + esc(MODELS[k].label) + (MODELS[k].hybrid ? ' (hybrid)' : '') + '</option>').join('') +
          '</select>' +
          '<button type="button" class="pg-btn" data-action="reset">Reset</button>' +
          '<button type="button" class="pg-btn" data-action="shuffle">Shuffle</button>' +
          '<button type="button" class="pg-btn pg-btn-primary" data-action="apply">Apply ordering rule</button>' +
        '</div>' +
      '</div>' +
      '<div class="pg-cols" aria-hidden="true"><span></span><span>Predicate</span><span>Selectivity <i>s</i></span><span><i>q</i><sub>i</sub></span><span>Docs</span><span></span></div>' +
      '<ol class="pg-rows" aria-label="Filters in the order you entered them"></ol>' +
      '<div class="pg-library"><span class="pg-h-small">Drag in</span><ul class="pg-presets">' + PRESETS.map(presetHTML).join('') + '</ul></div>' +
      '<div class="pg-workload">' +
      field('Documents <i>N</i>', 'min="1" data-global="N" value="' + esc(state.N) + '"') +
      field('Average doc length', 'min="1" data-global="len" value="' + esc(state.len) + '"') +
      field('Preamble <i>q</i><sub>pre</sub>', 'min="0" data-global="qpre" value="' + esc(state.qpre) + '"') +
      '</div>' +
      '<details class="pg-details" data-out="details"><summary>Show the math</summary><div data-out="math"></div></details>' +
      '</div>'
    );
  }

  function parseConfig(state) {
    const errors = {};
    const num = (str) => (String(str).trim() === '' ? NaN : Number(str));
    const cfg = { N: num(state.N), len: num(state.len), qpre: num(state.qpre) };
    if (!(Number.isInteger(cfg.N) && cfg.N >= 1 && cfg.N <= 1e8)) errors['g:N'] = 'Documents must be a whole number of at least 1.';
    if (!(cfg.len >= 1 && cfg.len <= 1e6)) errors['g:len'] = 'Average document length must be at least 1 token.';
    if (!(Number.isInteger(cfg.qpre) && cfg.qpre >= 0 && cfg.qpre <= 1e5)) errors['g:qpre'] = 'q_pre must be a whole number of tokens, 0 or more.';
    const filters = state.filters.map((f, i) => {
      const s = num(f.s);
      const q = num(f.q);
      const name = f.name.trim() || 'Filter ' + (i + 1);
      if (!(s >= 0 && s <= 1)) errors[f.id + ':s'] = 'Selectivity of "' + name + '" must be between 0 and 1.';
      if (!(Number.isInteger(q) && q >= 1 && q <= 1e5)) errors[f.id + ':q'] = 'Instruction length for "' + name + '" must be a whole number of tokens, 1 or more.';
      return { id: f.id, name, s, q, color: f.color };
    });
    return { cfg, filters, errors };
  }

  // Animate elements from their previous position to their new one (FLIP via Web Animations API).
  function flip(rootEl, selector, key, mutate, duration) {
    const before = {};
    rootEl.querySelectorAll(selector).forEach((n) => (before[n.dataset[key]] = n.getBoundingClientRect()));
    mutate();
    if (reduceMotion()) return;
    rootEl.querySelectorAll(selector).forEach((n) => {
      const b = before[n.dataset[key]];
      if (!b || !n.animate) return;
      const a = n.getBoundingClientRect();
      const dx = b.left - a.left;
      const dy = b.top - a.top;
      if (Math.abs(dx) < 1 && Math.abs(dy) < 1) return;
      n.animate([{ transform: 'translate(' + dx + 'px,' + dy + 'px)' }, { transform: 'none' }], { duration: duration || 520, easing: 'cubic-bezier(.2,.8,.2,1)' });
    });
  }

  function dotLabel(item, tag) {
    return item.order.map((f) => f.name).join(' → ') + ': ' + fmtTime(item.total) + (tag ? ' (' + tag + ')' : '') + ' (click to apply)';
  }

  function diamondPoints(cx, cy, r) {
    return cx.toFixed(1) + ',' + (cy - r).toFixed(1) + ' ' +
      (cx + r).toFixed(1) + ',' + cy.toFixed(1) + ' ' +
      cx.toFixed(1) + ',' + (cy + r).toFixed(1) + ' ' +
      (cx - r).toFixed(1) + ',' + cy.toFixed(1);
  }

  function mount(el) {
    const state = defaultState();
    el.innerHTML = skeleton(state);
    const out = (k) => el.querySelector('[data-out="' + k + '"]');
    const rowsEl = el.querySelector('.pg-rows');
    const presetsEl = el.querySelector('.pg-presets');
    const errEl = out('err');
    const visualsEl = out('visuals');
    const chainEl = out('chain');
    const optEl = out('opt');
    const entEl = out('ent');
    const verdictEl = out('verdict');
    const plotWrapEl = out('plot-wrap');
    const plotTitleEl = out('plot-title');
    const bestKeyEl = out('best-key');
    const dotsGroup = out('dots');
    const yoursRing = el.querySelector('.pg-dot-yours');
    const loEl = out('lo');
    const hiEl = out('hi');
    const plotMsgEl = out('plot-msg');
    const detailsEl = out('details');
    const mathEl = out('math');

    let lastSol = null;
    let lastCfg = null;
    let lastCm = null;
    let lastChipSig = '';
    let mathDirty = true;
    let plotItems = [];
    let dotPool = [];
    let dotRoles = [];
    let bulkPath = null;
    let bestPolygon = null;

    function renderRows() {
      const total = state.filters.length;
      rowsEl.innerHTML = state.filters.map((f, i) => rowHTML(f, i, total)).join('');
      rowsEl.querySelectorAll('.pg-range').forEach(paintRange);
      presetsEl.classList.toggle('is-full', total >= MAX_FILTERS);
    }

    function refreshRows() {
      const total = state.filters.length;
      [].forEach.call(rowsEl.children, (li, i) => {
        li.querySelector('.pg-badge').textContent = i + 1;
        li.querySelector('[data-move="-1"]').disabled = i === 0;
        li.querySelector('[data-move="1"]').disabled = i === total - 1;
        li.querySelector('.pg-remove').disabled = total === 1;
      });
    }

    function markErrors(errors) {
      el.querySelectorAll('input.pg-num').forEach((input) => {
        const row = input.closest('.pg-row');
        const key = input.dataset.global ? 'g:' + input.dataset.global : (row ? row.dataset.id : '') + ':' + input.dataset.field;
        const bad = key in errors;
        input.classList.toggle('is-invalid', bad);
        input.setAttribute('aria-invalid', bad ? 'true' : 'false');
      });
    }

    // expected survivors after each stage
    function survivors(cfg, order) {
      let alive = cfg.N;
      return order.map((f) => (alive *= f.s));
    }

    function stageRow(s, j, hybrid) {
      const cell = (r) => fmtTime(r.t) + (r.bound === 'memory' && r.t > 0 ? ' <span class="pg-tag">memory-bound</span>' : '');
      return (
        '<tr><td>' + (j + 1) + '</td><td class="pg-left"><span class="pg-dot-c" style="--c:' + s.filter.color + '"></span>' + esc(s.filter.name) + '</td>' +
        '<td>' + fmtInt(s.docsIn) + '</td><td>' + fmtInt(s.n) + '</td>' +
        '<td>' + cell(s.proj) + '</td><td>' + cell(s.attn) + '</td>' + (hybrid ? '<td>' + cell(s.lin) + '</td>' : '') + '<td>' + cell(s.mlp) + '</td>' +
        '<td><strong>' + fmtTime(s.total) + '</strong></td></tr>'
      );
    }

    function renderMath() {
      if (!lastSol || !lastCm) return;
      const sol = lastSol;
      const cm = lastCm;
      const hybrid = !!cm.LLM.hybrid;
      const m = sol.filters.length;
      const opt = sol.optimal;
      let math = '';
      if (m > 1) {
        const rankRows = sol.ranked
          .map(
            (f, i) =>
              '<tr><td>' + (i + 1) + '</td><td class="pg-left"><span class="pg-dot-c" style="--c:' + f.color + '"></span>' + esc(f.name) + '</td><td>' +
              fmtMs(f.ask) + '</td><td>' + fmtMs(f.scan) + '</td><td>' + (isFinite(f.rank) ? fmtMs(f.rank) : '&infin;') + '</td></tr>'
          )
          .join('');
        const candRows = sol.candidates
          .slice()
          .sort((a, b) => a.cost - b.cost)
          .map(
            (c) =>
              '<tr' + (c === sol.best ? ' class="is-best"' : '') + '><td class="pg-left">' + c.order.map((f) => esc(f.name)).join(' &rarr; ') + '</td><td>' + fmtTime(c.cost) + '</td></tr>'
          )
          .join('');
        math =
          '<div class="pg-h-small pg-mt">Rank filters, ms per document</div>' +
          '<div class="pg-scroll"><table class="pg-table"><thead><tr><th>#</th><th class="pg-left">Filter</th><th>ask</th><th>scan</th><th>ask / (1 &minus; <i>s</i>)</th></tr></thead><tbody>' + rankRows + '</tbody></table></div>' +
          '<div class="pg-h-small pg-mt">Candidate orders, each filter tried first</div>' +
          '<div class="pg-scroll"><table class="pg-table"><thead><tr><th class="pg-left">Order</th><th>S(&pi;)</th></tr></thead><tbody>' + candRows + '</tbody></table></div>';
      }
      const kv = sol.kv;
      const kvWhat = hybrid ? 'KV and Gated DeltaNet state' : 'KV';
      const kvNote =
        kv.perBatch < 1
          ? 'One document’s prefix ' + kvWhat + ' (' + (kv.perDocBytes / 1e9).toFixed(2) + ' GB) does not fit in the free HBM (' + (kv.freeBytes / 1e9).toFixed(2) + ' GB).'
          : kvWhat + ' per document ' + (kv.perDocBytes / 1e9).toFixed(3) + ' GB; ' + (kv.freeBytes / 1e9).toFixed(2) + ' GB free, so ' + fmtInt(kv.perBatch) + ' documents per batch (' + fmtInt(kv.batches) + (kv.batches === 1 ? ' batch' : ' batches') + ').';
      math +=
        '<div class="pg-h-small pg-mt">Stage costs, ordering rule</div>' +
        '<div class="pg-scroll"><table class="pg-table"><thead><tr><th>#</th><th class="pg-left">Filter</th><th>Docs in</th><th>Tokens</th><th><i>T</i><sub>proj</sub></th><th><i>T</i><sub>attn</sub></th>' + (hybrid ? '<th><i>T</i><sub>lin</sub></th>' : '') + '<th><i>T</i><sub>mlp</sub></th><th>Stage</th></tr></thead><tbody>' +
        opt.stages.map((s, j) => stageRow(s, j, hybrid)).join('') +
        '<tr class="pg-total"><td></td><td class="pg-left">Conjunction SoL</td><td></td><td>' + fmtInt(opt.stages.reduce((a, s) => a + s.n, 0)) + '</td><td>' + fmtTime(opt.proj) + '</td><td>' + fmtTime(opt.attn) + '</td>' + (hybrid ? '<td>' + fmtTime(opt.lin) + '</td>' : '') + '<td>' + fmtTime(opt.mlp) + '</td><td><strong>' + fmtTime(opt.total) + '</strong></td></tr>' +
        '</tbody></table></div><div class="pg-note">The total applies the roofline to combined work, so it can be lower than the sum of stage times.</div>' +
        (hybrid ? '<div class="pg-note"><i>T</i><sub>proj</sub> includes the Gated DeltaNet projections; <i>T</i><sub>lin</sub> is the chunked delta rule, the short convolutions, and reading or writing each document’s state checkpoint (' + (cm.B_STATE / 1e6).toFixed(1) + ' MB).</div>' : '') +
        '<div class="pg-note">' + kvNote + '</div>';
      mathEl.innerHTML = math;
      mathDirty = false;
    }

    // Update the pooled SVG dot plot in place inside a fixed 640x88 viewBox
    // so dragging sliders produces zero layout shift and stays under 60fps
    // even with 6 filters (720 orderings) under 4x CPU throttling.
    function updatePlot(all, yoursKey, ruleKey, optTotal) {
      const W = 640, padL = 14, padR = 14, axisY = 60, maxStack = 44;
      const n = all.length;
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < n; i++) {
        const v = all[i].total;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      const span = hi - lo || 1;
      const scale = (W - padL - padR) / span;
      const placed = new Array(n);
      for (let i = 0; i < n; i++) {
        placed[i] = { a: all[i], cx: padL + (all[i].total - lo) * scale, lane: 0 };
      }
      placed.sort((p, q) => p.cx - q.cx);
      const lanes = [];
      for (let i = 0; i < n; i++) {
        const cx = placed[i].cx;
        let lane = -1;
        for (let l = 0; l < lanes.length; l++) {
          if (cx - lanes[l] >= 9) { lane = l; break; }
        }
        if (lane === -1) lane = lanes.length;
        lanes[lane] = cx;
        placed[i].lane = lane;
      }
      const laneStep = lanes.length > 1 ? Math.min(9, maxStack / (lanes.length - 1)) : 9;

      let yoursIdx = -1, ruleIdx = -1, bestIdx = 0;
      let rank = 1;
      for (let i = 0; i < n; i++) {
        const item = placed[i].a;
        const k = orderKey(item.order);
        if (k === yoursKey) yoursIdx = i;
        if (k === ruleKey) ruleIdx = i;
        if (item.total < placed[bestIdx].a.total) bestIdx = i;
        if (item.total < optTotal - 1e-12) rank++;
      }
      const showBest = bestIdx !== ruleIdx;
      plotItems = placed;

      // For large permutation counts (6 filters = 720 orderings), draw
      // background dots in a single <path> so 4x-throttled SVG layout stays
      // well within a 60fps frame budget, while keeping key orderings as
      // individual focusable buttons and supporting click-to-apply anywhere.
      const bulkMode = n > 120;
      const poolSize = bulkMode ? 2 : n;
      if (dotPool.length !== poolSize || (bulkMode ? !bulkPath : !!bulkPath)) {
        dotsGroup.textContent = '';
        dotPool = new Array(poolSize);
        dotRoles = new Array(poolSize);
        bulkPath = null;
        const frag = document.createDocumentFragment();
        if (bulkMode) {
          bulkPath = document.createElementNS(SVG_NS, 'path');
          bulkPath.setAttribute('class', 'pg-dot pg-dot-bulk');
          frag.appendChild(bulkPath);
        }
        for (let i = 0; i < poolSize; i++) {
          const c = document.createElementNS(SVG_NS, 'circle');
          c.setAttribute('r', '3.4');
          c.setAttribute('class', 'pg-dot');
          c.setAttribute('tabindex', '0');
          c.setAttribute('role', 'button');
          c.dataset.dotIdx = String(i);
          frag.appendChild(c);
          dotPool[i] = c;
          dotRoles[i] = 'dot';
        }
        bestPolygon = document.createElementNS(SVG_NS, 'polygon');
        bestPolygon.setAttribute('class', 'pg-dot-best');
        bestPolygon.setAttribute('tabindex', '0');
        bestPolygon.setAttribute('role', 'button');
        bestPolygon.style.display = 'none';
        frag.appendChild(bestPolygon);
        dotsGroup.appendChild(frag);
      }

      if (bulkMode) {
        let pathD = '';
        for (let i = 0; i < n; i++) {
          const d = placed[i];
          const cy = axisY - 12 - d.lane * laneStep;
          d.cy = cy;
          if (i === ruleIdx || (showBest && i === bestIdx) || i === yoursIdx) continue;
          pathD += 'M' + (d.cx - 3.4).toFixed(1) + ',' + cy.toFixed(1) + 'a3.4,3.4 0 1,0 6.8,0a3.4,3.4 0 1,0 -6.8,0';
        }
        bulkPath.setAttribute('d', pathD);

        const configureHighlight = (slot, idx, isRule, tag) => {
          const c = dotPool[slot];
          if (idx < 0) { c.style.display = 'none'; return; }
          const d = placed[idx];
          c.style.display = '';
          c.dataset.dotIdx = String(idx);
          c.setAttribute('cx', d.cx.toFixed(1));
          c.setAttribute('cy', d.cy.toFixed(1));
          c.setAttribute('r', isRule ? '4.6' : '3.4');
          c.setAttribute('class', isRule ? 'pg-dot-rule' : 'pg-dot');
          const lbl = dotLabel(d.a, tag);
          c.setAttribute('aria-label', lbl);
          let t = c.firstChild;
          if (!t) { t = document.createElementNS(SVG_NS, 'title'); c.appendChild(t); }
          t.textContent = lbl;
        };

        configureHighlight(0, yoursIdx !== ruleIdx && !(showBest && yoursIdx === bestIdx) ? yoursIdx : -1, false, 'your order');
        configureHighlight(1, ruleIdx, true, ruleIdx === yoursIdx ? 'rule, your order' : 'rule');
        if (showBest) {
          const bd = placed[bestIdx];
          bestPolygon.style.display = '';
          bestPolygon.setAttribute('points', diamondPoints(bd.cx, bd.cy, 5.4));
          bestPolygon.dataset.dotIdx = String(bestIdx);
          const lbl = dotLabel(bd.a, bestIdx === yoursIdx ? 'best, your order' : 'best');
          bestPolygon.setAttribute('aria-label', lbl);
          let t = bestPolygon.firstChild;
          if (!t) { t = document.createElementNS(SVG_NS, 'title'); bestPolygon.appendChild(t); }
          t.textContent = lbl;
        } else {
          bestPolygon.style.display = 'none';
        }
      } else {
        const eagerLabels = n <= 24;
        for (let i = 0; i < n; i++) {
          const d = placed[i];
          const cy = axisY - 12 - d.lane * laneStep;
          d.cy = cy;
          const c = dotPool[i];
          if (showBest && i === bestIdx) {
            if (dotRoles[i] !== 'hidden') {
              c.style.display = 'none';
              dotRoles[i] = 'hidden';
            }
            bestPolygon.style.display = '';
            bestPolygon.setAttribute('points', diamondPoints(d.cx, cy, 5.4));
            bestPolygon.dataset.dotIdx = String(i);
            const tag = i === yoursIdx ? 'best, your order' : 'best';
            const lbl = dotLabel(d.a, tag);
            bestPolygon.setAttribute('aria-label', lbl);
            let t = bestPolygon.firstChild;
            if (!t) { t = document.createElementNS(SVG_NS, 'title'); bestPolygon.appendChild(t); }
            t.textContent = lbl;
            continue;
          }
          const isRule = i === ruleIdx;
          const role = isRule ? 'rule' : 'dot';
          if (dotRoles[i] !== role) {
            if (dotRoles[i] === 'hidden') c.style.display = '';
            c.setAttribute('r', isRule ? '4.6' : '3.4');
            c.setAttribute('class', isRule ? 'pg-dot-rule' : 'pg-dot');
            dotRoles[i] = role;
          }
          c.setAttribute('cx', d.cx.toFixed(1));
          c.setAttribute('cy', cy.toFixed(1));
          if (eagerLabels || isRule || i === yoursIdx) {
            const tags = [];
            if (isRule) tags.push('rule');
            if (i === yoursIdx) tags.push('your order');
            const lbl = dotLabel(d.a, tags.join(', '));
            c.setAttribute('aria-label', lbl);
            let t = c.firstChild;
            if (!t) { t = document.createElementNS(SVG_NS, 'title'); c.appendChild(t); }
            t.textContent = lbl;
          } else if (c.firstChild) {
            c.removeChild(c.firstChild);
          }
        }
        if (!showBest && bestPolygon && bestPolygon.style.display !== 'none') bestPolygon.style.display = 'none';

        // Keep highlighted dots above background dots without creating duplicate buttons.
        if (ruleIdx >= 0 && dotPool[ruleIdx]) dotsGroup.appendChild(dotPool[ruleIdx]);
        if (showBest && bestPolygon) dotsGroup.appendChild(bestPolygon);
      }

      if (yoursIdx >= 0) {
        const yd = placed[yoursIdx];
        const ycy = axisY - 12 - yd.lane * laneStep;
        yoursRing.setAttribute('cx', yd.cx.toFixed(1));
        yoursRing.setAttribute('cy', ycy.toFixed(1));
        yoursRing.style.display = '';
      } else {
        yoursRing.style.display = 'none';
      }

      plotTitleEl.textContent = 'All ' + fmtInt(n) + ' orderings';
      bestKeyEl.hidden = !showBest;
      loEl.textContent = fmtTime(lo);
      hiEl.textContent = fmtTime(hi);
      plotMsgEl.textContent =
        rank === 1
          ? 'The rule’s order is the fastest of all ' + fmtInt(n) + '.'
          : 'The rule’s order ranks ' + ordinal(rank) + ' of ' + fmtInt(n) + '; the best is ' + (((optTotal - lo) / optTotal) * 100).toFixed(2) + '% quicker.';
    }

    // Lazily populate tooltip & aria-label when hovering/focusing any dot in large plots (n > 24).
    function hydrateDotLabel(target) {
      const idx = target && target.dataset && target.dataset.dotIdx;
      if (idx === undefined) return;
      const d = plotItems[Number(idx)];
      if (!d) return;
      const lbl = dotLabel(d.a, '');
      if (target.getAttribute('aria-label') !== lbl) target.setAttribute('aria-label', lbl);
      let t = target.firstChild;
      if (!t) { t = document.createElementNS(SVG_NS, 'title'); target.appendChild(t); }
      if (t.textContent !== lbl) t.textContent = lbl;
    }

    dotsGroup.addEventListener('pointerover', (e) => hydrateDotLabel(e.target));
    dotsGroup.addEventListener('focusin', (e) => hydrateDotLabel(e.target));

    function updateRowReadouts(cfg, sol) {
      const outDocs = survivors(cfg, sol.filters);
      sol.filters.forEach((f, j) => {
        const li = rowsEl.querySelector('[data-id="' + f.id + '"]');
        if (!li) return;
        const st = sol.entered.stages[j];
        li.querySelector('[data-io]').textContent = fmtInt(st.docsIn) + ' → ' + fmtInt(outDocs[j]);
        li.querySelector('.pg-io-in').style.transform = 'scaleX(' + (st.docsIn / cfg.N) + ')';
        li.querySelector('.pg-io-out').style.transform = 'scaleX(' + (outDocs[j] / cfg.N) + ')';
      });
    }

    function update() {
      const { cfg, filters, errors } = parseConfig(state);
      markErrors(errors);
      const keys = Object.keys(errors);
      if (keys.length) {
        errEl.textContent = errors[keys[0]];
        errEl.hidden = false;
        visualsEl.hidden = true;
        detailsEl.hidden = true;
        lastSol = null;
        return;
      }
      errEl.hidden = true;
      visualsEl.hidden = false;
      detailsEl.hidden = false;

      const cm = COST_MODELS[state.model];
      const sol = cm.solve(cfg, filters);
      const m = sol.filters.length;
      const opt = sol.optimal;
      const ent = sol.entered;
      const same = sol.best.order.every((f, i) => f.index === i);
      const gain = ent.total - opt.total;
      const gainPct = ent.total > 0 ? (gain / ent.total) * 100 : 0;

      const chipSig = sol.best.order.map((f, j) => f.id + ':' + f.index + ':' + j + ':' + f.name).join('|');
      if (chipSig !== lastChipSig) {
        const chipsHTML = sol.best.order
          .map((f, j) => {
            const moved = f.index !== j;
            return (
              '<li class="pg-chip' + (moved ? ' is-moved' : '') + '" data-chip="' + f.id + '" style="--c:' + f.color + '">' +
              '<span class="pg-badge">' + (j + 1) + '</span><span class="pg-chip-name">' + esc(f.name) + '</span>' +
              (moved ? '<span class="pg-chip-was">was ' + ordinal(f.index + 1) + '</span>' : '') + '</li>'
            );
          })
          .join('');
        flip(chainEl, '[data-chip]', 'chip', () => {
          chainEl.innerHTML = chipsHTML;
        });
        lastChipSig = chipSig;
      }

      optEl.textContent = fmtTime(opt.total);
      entEl.textContent = fmtTime(ent.total);
      const verdict = m === 1 ? 'Single filter'
        : same ? 'Your order matches the ordering rule'
        : Math.abs(gain) < 1e-12 ? 'Both orders have the same SoL estimate'
        : gain > 0 ? 'The rule lowers the SoL estimate by ' + fmtTime(gain) + ' (' + gainPct.toFixed(2) + '%)'
        : 'Your order has a lower SoL estimate by ' + fmtTime(-gain) + ' (' + (-gainPct).toFixed(2) + '%)';
      verdictEl.textContent = verdict;
      verdictEl.classList.toggle('is-gain', !same && gain > 1e-12);

      if (m > 1 && m <= MAX_BRUTE_FORCE) {
        plotWrapEl.hidden = false;
        const all = cm.allOrders(sol.filters, cfg);
        updatePlot(all, orderKey(sol.filters), orderKey(sol.best.order), opt.total);
      } else {
        plotWrapEl.hidden = true;
      }

      updateRowReadouts(cfg, sol);
      lastSol = sol;
      lastCfg = cfg;
      lastCm = cm;
      mathDirty = true;
      if (detailsEl.open) renderMath();
    }

    detailsEl.addEventListener('toggle', () => {
      if (detailsEl.open && mathDirty) renderMath();
    });

    function reorderTo(ids) {
      flip(rowsEl, '.pg-row', 'id', () => {
        state.filters.sort((a, b) => ids.indexOf(String(a.id)) - ids.indexOf(String(b.id)));
        renderRows();
      }, 480);
      update();
    }

    function syncOrderFromDom() {
      const ids = [].map.call(rowsEl.children, (li) => li.dataset.id);
      state.filters.sort((a, b) => ids.indexOf(String(a.id)) - ids.indexOf(String(b.id)));
      refreshRows();
      update();
    }

    function addFilter(presetIndex, at) {
      if (state.filters.length >= MAX_FILTERS) return null;
      const p = PRESETS[presetIndex];
      const f = newFilter(state, p.name, p.s, p.q, p.custom);
      state.filters.splice(at === undefined ? state.filters.length : at, 0, f);
      renderRows();
      update();
      return f;
    }

    function loadDefault() {
      Object.assign(state, defaultState(), { model: state.model });
      ['N', 'len', 'qpre'].forEach((k) => (el.querySelector('[data-global="' + k + '"]').value = state[k]));
      flip(rowsEl, '.pg-row', 'id', renderRows, 380);
      update();
    }

    // ── events ───────────────────────────────────────────────────────────
    function applyInput(target) {
      if (target.dataset.global) state[target.dataset.global] = target.value;
      else if (target.dataset.field) {
        const row = target.closest('.pg-row');
        const f = row && state.filters.find((x) => String(x.id) === row.dataset.id);
        if (f) f[target.dataset.field] = target.value;
      }
    }

    el.addEventListener('change', (e) => {
      if (!e.target.matches('[data-model]')) return;
      state.model = e.target.value;
      el.querySelector('.pg-sub').innerHTML = subtitle(state.model);
      update();
    });

    el.addEventListener('input', (e) => {
      const t = e.target;
      if (t.classList.contains('pg-range')) {
        const num = t.closest('[data-pair]').querySelector('.pg-num');
        paintRange(t);
        num.value = t.value;
        applyInput(num);
        update();
      } else if (t.classList.contains('pg-num')) {
        const pair = t.closest('[data-pair]');
        const range = pair && pair.querySelector('.pg-range');
        if (range && String(t.value).trim() !== '' && isFinite(Number(t.value))) {
          range.value = t.value;
          paintRange(range);
        }
        applyInput(t);
        update();
      } else if (t.classList.contains('pg-name')) {
        applyInput(t);
        update();
      }
    });

    el.addEventListener('click', (e) => {
      const dot = e.target.closest('[data-dot-idx]');
      if (dot) {
        const d = plotItems[Number(dot.dataset.dotIdx)];
        if (d) reorderTo(orderAttr(d.a.order).split(','));
        return;
      }
      if (bulkPath && e.target === bulkPath && plotItems.length) {
        const svgRect = bulkPath.ownerSVGElement.getBoundingClientRect();
        const sx = ((e.clientX - svgRect.left) / svgRect.width) * 640;
        const sy = ((e.clientY - svgRect.top) / svgRect.height) * 88;
        let nearest = null, bestDist = Infinity;
        for (let i = 0; i < plotItems.length; i++) {
          const d = plotItems[i];
          const dist = Math.hypot(d.cx - sx, d.cy - sy);
          if (dist < bestDist) { bestDist = dist; nearest = d; }
        }
        if (nearest && bestDist < 12) reorderTo(orderAttr(nearest.a.order).split(','));
        return;
      }
      const btn = e.target.closest('button');
      const row = e.target.closest('.pg-row');
      const preset = e.target.closest('.pg-preset');
      if (preset && !btn) {
        if (preset.dataset.justDragged) {
          delete preset.dataset.justDragged;
          return;
        }
        const f = addFilter(Number(preset.dataset.preset));
        const input = f && rowsEl.querySelector('[data-id="' + f.id + '"] .pg-name');
        if (input) input.focus();
        return;
      }
      if (!btn) return;
      const action = btn.dataset.action;
      if (action === 'reset') {
        loadDefault();
      } else if (action === 'apply' && lastSol) {
        reorderTo(lastSol.best.order.map((f) => String(f.id)));
      } else if (action === 'shuffle' && state.filters.length > 1) {
        const before = state.filters.map((f) => f.id).join();
        let ids;
        do {
          ids = state.filters.map((f) => String(f.id));
          for (let i = ids.length - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            [ids[i], ids[j]] = [ids[j], ids[i]];
          }
        } while (ids.join() === before);
        reorderTo(ids);
      } else if (row && btn.dataset.remove && state.filters.length > 1) {
        state.filters = state.filters.filter((f) => String(f.id) !== row.dataset.id);
        renderRows();
        update();
      } else if (row && btn.dataset.move) {
        const i = state.filters.findIndex((f) => String(f.id) === row.dataset.id);
        const j = i + Number(btn.dataset.move);
        if (j < 0 || j >= state.filters.length) return;
        flip(rowsEl, '.pg-row', 'id', () => {
          state.filters.splice(j, 0, state.filters.splice(i, 1)[0]);
          renderRows();
        }, 300);
        update();
        const again = rowsEl.querySelector('[data-id="' + row.dataset.id + '"] [data-move="' + btn.dataset.move + '"]');
        if (again && !again.disabled) again.focus();
      }
    });

    el.addEventListener('keydown', (e) => {
      const preset = e.target.closest && e.target.closest('.pg-preset');
      if (preset && (e.key === 'Enter' || e.key === ' ')) {
        e.preventDefault();
        preset.click();
      }
      const dot = e.target.closest && e.target.closest('[data-dot-idx]');
      if (dot && (e.key === 'Enter' || e.key === ' ')) {
        e.preventDefault();
        const d = plotItems[Number(dot.dataset.dotIdx)];
        if (d) reorderTo(orderAttr(d.a.order).split(','));
      }
    });

    // ── native pointer-capture drag and drop (no external library) ───────
    function createGhost(source, rect) {
      const ghost = source.cloneNode(true);
      ghost.classList.add('pg-drag-ghost');
      ghost.style.width = rect.width + 'px';
      ghost.style.left = rect.left + 'px';
      ghost.style.top = rect.top + 'px';
      ghost.setAttribute('aria-hidden', 'true');
      // Keep the ghost inside the playground so the .prose .pg styles still apply.
      el.appendChild(ghost);
      return ghost;
    }

    // Reordering rows by dragging .pg-handle (which has touch-action: none).
    // Capture the pointer on rowsEl (the stable parent) so re-inserting row
    // during reorder never drops pointer capture.
    rowsEl.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 && e.pointerType === 'mouse') return;
      const handle = e.target.closest('.pg-handle');
      const row = handle && handle.closest('.pg-row');
      if (!row || state.filters.length < 2) return;
      e.preventDefault();
      rowsEl.setPointerCapture(e.pointerId);
      const rect = row.getBoundingClientRect();
      const offsetY = e.clientY - rect.top;
      const ghost = createGhost(row, rect);
      row.classList.add('is-ghost');
      el.classList.add('is-dragging');

      function onMove(ev) {
        ghost.style.transform = 'translate3d(0,' + (ev.clientY - offsetY - rect.top) + 'px,0) rotate(1deg)';
        const siblings = [].filter.call(rowsEl.children, (c) => c !== row);
        let insertBefore = null;
        for (let i = 0; i < siblings.length; i++) {
          const r = siblings[i].getBoundingClientRect();
          if (ev.clientY < r.top + r.height / 2) {
            insertBefore = siblings[i];
            break;
          }
        }
        if (insertBefore !== row.nextSibling) {
          flip(rowsEl, '.pg-row:not(.is-ghost)', 'id', () => {
            rowsEl.insertBefore(row, insertBefore);
          }, 180);
        }
      }

      function onEnd() {
        rowsEl.removeEventListener('pointermove', onMove);
        rowsEl.removeEventListener('pointerup', onEnd);
        rowsEl.removeEventListener('pointercancel', onEnd);
        ghost.remove();
        row.classList.remove('is-ghost');
        el.classList.remove('is-dragging');
        syncOrderFromDom();
      }

      rowsEl.addEventListener('pointermove', onMove);
      rowsEl.addEventListener('pointerup', onEnd);
      rowsEl.addEventListener('pointercancel', onEnd);
    });

    // Dragging a preset chip into .pg-rows (taps still click normally;
    // pointer capture starts only after moving past a small drag threshold
    // so vertical page scroll on touch devices is never trapped).
    presetsEl.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 && e.pointerType === 'mouse') return;
      if (state.filters.length >= MAX_FILTERS) return;
      const preset = e.target.closest('.pg-preset');
      if (!preset) return;
      const startX = e.clientX;
      const startY = e.clientY;
      const rect = preset.getBoundingClientRect();
      let dragging = false;
      let ghost = null;

      function onMove(ev) {
        const dx = ev.clientX - startX;
        const dy = ev.clientY - startY;
        if (!dragging) {
          // On touch, yield to vertical scroll if the gesture is predominantly vertical before dragging into rows.
          if (Math.hypot(dx, dy) < 6) return;
          dragging = true;
          try { preset.setPointerCapture(e.pointerId); } catch (_) {}
          ghost = createGhost(preset, rect);
          el.classList.add('is-dragging');
        }
        ghost.style.transform = 'translate3d(' + dx + 'px,' + dy + 'px,0)';
      }

      function onEnd(ev) {
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onEnd);
        window.removeEventListener('pointercancel', onEnd);
        if (!dragging) return;
        ghost.remove();
        el.classList.remove('is-dragging');
        preset.dataset.justDragged = '1';
        const rowsRect = rowsEl.getBoundingClientRect();
        if (ev.clientX >= rowsRect.left && ev.clientX <= rowsRect.right && ev.clientY >= rowsRect.top - 24 && ev.clientY <= rowsRect.bottom + 24) {
          const children = [].slice.call(rowsEl.children);
          let at = children.length;
          for (let i = 0; i < children.length; i++) {
            const r = children[i].getBoundingClientRect();
            if (ev.clientY < r.top + r.height / 2) { at = i; break; }
          }
          const index = Number(preset.dataset.preset);
          const f = addFilter(index, at);
          const input = f && PRESETS[index].custom && rowsEl.querySelector('[data-id="' + f.id + '"] .pg-name');
          if (input) {
            input.focus();
            input.select();
          }
        }
      }

      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onEnd);
      window.addEventListener('pointercancel', onEnd);
    });

    el.classList.add('has-dnd');
    renderRows();
    update();
  }

  function init() {
    document.querySelectorAll('[data-filter-chain-calculator]').forEach(mount);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})(typeof window !== 'undefined' ? window : globalThis);
