import * as THREE from 'three';

function seededNoise(x: number, y: number, seed: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7 + seed * 74.7) * 43758.5453123;
  return s - Math.floor(s);
}

function createCanvas(size = 512): { canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D } {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  return { canvas, ctx };
}

function finalizeColorTexture(canvas: HTMLCanvasElement, maxAnisotropy: number): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = Math.min(8, Math.max(1, maxAnisotropy));
  tex.needsUpdate = true;
  return tex;
}

function finalizeLinearTexture(canvas: HTMLCanvasElement, maxAnisotropy: number): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.NoColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = Math.min(8, Math.max(1, maxAnisotropy));
  tex.needsUpdate = true;
  return tex;
}

export interface ProceduralTextureSet {
  lungColor: THREE.CanvasTexture;
  lungBump: THREE.CanvasTexture;
  brainColor: THREE.CanvasTexture;
  brainBump: THREE.CanvasTexture;
  heartColor: THREE.CanvasTexture;
  liverColor: THREE.CanvasTexture;
  kidneyColor: THREE.CanvasTexture;
  boneColor: THREE.CanvasTexture;
  boneBump: THREE.CanvasTexture;
  shadowDisc: THREE.CanvasTexture;
  dispose: () => void;
}

export function createAnatomicalTextures(maxAnisotropy: number): ProceduralTextureSet {
  // 1. Pulmonary pleural surface with delicate capillary lobules
  const { canvas: lc, ctx: lctx } = createCanvas(512);
  lctx.fillStyle = '#38768e';
  lctx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 420; i++) {
    const x = seededNoise(i, 1, 11) * 512;
    const y = seededNoise(i, 2, 11) * 512;
    const r = 10 + seededNoise(i, 3, 11) * 26;
    const grad = lctx.createRadialGradient(x, y, 2, x, y, r);
    const bright = seededNoise(i, 4, 11) > 0.5;
    grad.addColorStop(0, bright ? 'rgba(94, 195, 224, 0.22)' : 'rgba(20, 50, 74, 0.24)');
    grad.addColorStop(1, 'rgba(56, 118, 142, 0)');
    lctx.fillStyle = grad;
    lctx.beginPath();
    lctx.arc(x, y, r, 0, Math.PI * 2);
    lctx.fill();
  }
  lctx.strokeStyle = 'rgba(130, 220, 240, 0.14)';
  lctx.lineWidth = 1.2;
  for (let i = 0; i < 110; i++) {
    let x = seededNoise(i, 5, 19) * 512;
    let y = seededNoise(i, 6, 19) * 512;
    lctx.beginPath();
    lctx.moveTo(x, y);
    for (let s = 0; s < 5; s++) {
      x += (seededNoise(i + s, 7, 19) - 0.5) * 44;
      y += (seededNoise(i + s, 8, 19) - 0.5) * 44;
      lctx.lineTo(x, y);
    }
    lctx.stroke();
  }

  const { canvas: lbc, ctx: lbctx } = createCanvas(256);
  lbctx.fillStyle = '#808080';
  lbctx.fillRect(0, 0, 256, 256);
  for (let i = 0; i < 320; i++) {
    const x = seededNoise(i, 1, 23) * 256;
    const y = seededNoise(i, 2, 23) * 256;
    const r = 6 + seededNoise(i, 3, 23) * 16;
    const g = lbctx.createRadialGradient(x, y, 1, x, y, r);
    g.addColorStop(0, 'rgba(220,220,220,0.32)');
    g.addColorStop(1, 'rgba(90,90,90,0)');
    lbctx.fillStyle = g;
    lbctx.beginPath();
    lbctx.arc(x, y, r, 0, Math.PI * 2);
    lbctx.fill();
  }

  // 2. Cerebral cortex gyri & sulci
  const { canvas: bc, ctx: bctx } = createCanvas(512);
  const { canvas: bbc, ctx: bbctx } = createCanvas(512);
  bctx.fillStyle = '#2d4b6e';
  bctx.fillRect(0, 0, 512, 512);
  bbctx.fillStyle = '#404040';
  bbctx.fillRect(0, 0, 512, 512);

  for (let i = 0; i < 190; i++) {
    let x = seededNoise(i, 1, 41) * 512;
    let y = seededNoise(i, 2, 41) * 512;
    const width = 10 + seededNoise(i, 3, 41) * 10;
    const drawFold = (ctx: CanvasRenderingContext2D, color: string, lw: number) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      let cx = x;
      let cy = y;
      ctx.moveTo(cx, cy);
      let angle = seededNoise(i, 4, 41) * Math.PI * 2;
      for (let s = 0; s < 6; s++) {
        angle += (seededNoise(i, s + 5, 41) - 0.5) * 1.6;
        cx += Math.cos(angle) * 24;
        cy += Math.sin(angle) * 24;
        ctx.lineTo(cx, cy);
      }
      ctx.stroke();
    };
    drawFold(bctx, 'rgba(13, 27, 48, 0.55)', width + 5);
    drawFold(bctx, 'rgba(84, 152, 212, 0.42)', width);
    drawFold(bctx, 'rgba(148, 210, 248, 0.18)', width * 0.45);
    drawFold(bbctx, 'rgba(20, 20, 20, 0.7)', width + 4);
    drawFold(bbctx, 'rgba(235, 235, 235, 0.65)', width * 0.8);
  }

  // 3. Cardiac myocardium fibrous texture
  const { canvas: hc, ctx: hctx } = createCanvas(512);
  hctx.fillStyle = '#4f3a65';
  hctx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 240; i++) {
    const y = (i / 240) * 512;
    hctx.strokeStyle = i % 3 === 0 ? 'rgba(196, 120, 180, 0.18)' : 'rgba(42, 26, 58, 0.25)';
    hctx.lineWidth = 2 + seededNoise(i, 2, 67) * 2;
    hctx.beginPath();
    hctx.moveTo(0, y);
    for (let x = 0; x <= 512; x += 32) {
      hctx.lineTo(x, y + Math.sin(x * 0.025 + i * 0.3) * 8);
    }
    hctx.stroke();
  }

  // 4. Hepatic parenchymal surface
  const { canvas: lvc, ctx: lvctx } = createCanvas(512);
  lvctx.fillStyle = '#435870';
  lvctx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 520; i++) {
    const x = seededNoise(i, 1, 83) * 512;
    const y = seededNoise(i, 2, 83) * 512;
    const r = 6 + seededNoise(i, 3, 83) * 22;
    const g = lvctx.createRadialGradient(x, y, 1, x, y, r);
    g.addColorStop(0, i % 2 === 0 ? 'rgba(126, 168, 198, 0.16)' : 'rgba(28, 39, 54, 0.22)');
    g.addColorStop(1, 'rgba(67, 88, 112, 0)');
    lvctx.fillStyle = g;
    lvctx.beginPath();
    lvctx.arc(x, y, r, 0, Math.PI * 2);
    lvctx.fill();
  }

  // 5. Renal cortex texture
  const { canvas: kc, ctx: kctx } = createCanvas(512);
  kctx.fillStyle = '#385d7c';
  kctx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 360; i++) {
    const x = seededNoise(i, 1, 97) * 512;
    const y = seededNoise(i, 2, 97) * 512;
    const r = 8 + seededNoise(i, 3, 97) * 20;
    const g = kctx.createRadialGradient(x, y, 1, x, y, r);
    g.addColorStop(0, 'rgba(110, 178, 218, 0.2)');
    g.addColorStop(1, 'rgba(56, 93, 124, 0)');
    kctx.fillStyle = g;
    kctx.beginPath();
    kctx.arc(x, y, r, 0, Math.PI * 2);
    kctx.fill();
  }

  // 6. Cortical ivory bone albedo + linear porous micro-grain bump texture
  const { canvas: boc, ctx: boctx } = createCanvas(512);
  const { canvas: bobc, ctx: bobctx } = createCanvas(512);
  boctx.fillStyle = '#ebe2cf';
  boctx.fillRect(0, 0, 512, 512);
  bobctx.fillStyle = '#848484';
  bobctx.fillRect(0, 0, 512, 512);

  // Subtle organic bone mineral mottling (warm cream / faint periosteal ochre)
  for (let i = 0; i < 420; i++) {
    const x = seededNoise(i, 1, 131) * 512;
    const y = seededNoise(i, 2, 131) * 512;
    const r = 8 + seededNoise(i, 3, 131) * 28;
    const g = boctx.createRadialGradient(x, y, 1, x, y, r);
    const bright = seededNoise(i, 4, 131) > 0.45;
    g.addColorStop(0, bright ? 'rgba(247, 241, 227, 0.20)' : 'rgba(196, 178, 148, 0.16)');
    g.addColorStop(1, 'rgba(235, 226, 207, 0)');
    boctx.fillStyle = g;
    boctx.beginPath();
    boctx.arc(x, y, r, 0, Math.PI * 2);
    boctx.fill();

    const bg = bobctx.createRadialGradient(x, y, 1, x, y, r * 0.7);
    bg.addColorStop(0, bright ? 'rgba(165, 165, 165, 0.18)' : 'rgba(102, 102, 102, 0.20)');
    bg.addColorStop(1, 'rgba(132, 132, 132, 0)');
    bobctx.fillStyle = bg;
    bobctx.beginPath();
    bobctx.arc(x, y, r * 0.7, 0, Math.PI * 2);
    bobctx.fill();
  }

  // Longitudinal Haversian striations & nutrient grooves along diaphysis axis
  for (let i = 0; i < 560; i++) {
    const x = seededNoise(i, 5, 137) * 512;
    const y = seededNoise(i, 6, 137) * 512;
    const len = 18 + seededNoise(i, 7, 137) * 42;
    const drift = (seededNoise(i, 8, 137) - 0.5) * 4.5;
    boctx.strokeStyle = i % 3 === 0 ? 'rgba(250, 245, 234, 0.16)' : 'rgba(168, 148, 120, 0.13)';
    boctx.lineWidth = 0.7 + seededNoise(i, 9, 137) * 1.1;
    boctx.beginPath();
    boctx.moveTo(x, y);
    boctx.lineTo(x + drift, y + len);
    boctx.stroke();

    bobctx.strokeStyle = i % 2 === 0 ? 'rgba(176, 176, 176, 0.25)' : 'rgba(84, 84, 84, 0.28)';
    bobctx.lineWidth = 0.8 + seededNoise(i, 10, 137) * 1.0;
    bobctx.beginPath();
    bobctx.moveTo(x, y);
    bobctx.lineTo(x + drift, y + len);
    bobctx.stroke();
  }

  // Fine trabecular & cortical osteon micro-pores
  for (let i = 0; i < 2400; i++) {
    const x = seededNoise(i, 11, 149) * 512;
    const y = seededNoise(i, 12, 149) * 512;
    const pr = 0.45 + seededNoise(i, 13, 149) * 1.25;
    boctx.fillStyle = i % 5 === 0 ? 'rgba(142, 124, 98, 0.16)' : 'rgba(175, 158, 132, 0.10)';
    boctx.beginPath();
    boctx.arc(x, y, pr, 0, Math.PI * 2);
    boctx.fill();

    bobctx.fillStyle = i % 4 === 0 ? 'rgba(38, 38, 38, 0.42)' : 'rgba(72, 72, 72, 0.30)';
    bobctx.beginPath();
    bobctx.arc(x, y, pr * 1.15, 0, Math.PI * 2);
    bobctx.fill();
  }

  // 7. Ground contact shadow + subtle neutral clinical reticle (avoids neon cyan underside tint)
  const { canvas: sc, ctx: sctx } = createCanvas(512);
  const rg = sctx.createRadialGradient(256, 256, 14, 256, 256, 240);
  rg.addColorStop(0, 'rgba(20, 26, 38, 0.58)');
  rg.addColorStop(0.5, 'rgba(10, 14, 22, 0.34)');
  rg.addColorStop(1, 'rgba(5, 7, 12, 0)');
  sctx.fillStyle = rg;
  sctx.fillRect(0, 0, 512, 512);
  sctx.strokeStyle = 'rgba(148, 163, 184, 0.11)';
  sctx.lineWidth = 1.2;
  sctx.beginPath();
  sctx.arc(256, 256, 165, 0, Math.PI * 2);
  sctx.stroke();
  sctx.strokeStyle = 'rgba(148, 163, 184, 0.07)';
  sctx.beginPath();
  sctx.arc(256, 256, 215, 0, Math.PI * 2);
  sctx.stroke();
  sctx.beginPath();
  sctx.moveTo(256, 36);
  sctx.lineTo(256, 476);
  sctx.moveTo(36, 256);
  sctx.lineTo(476, 256);
  sctx.stroke();

  const lungColor = finalizeColorTexture(lc, maxAnisotropy);
  const lungBump = finalizeLinearTexture(lbc, maxAnisotropy);
  const brainColor = finalizeColorTexture(bc, maxAnisotropy);
  const brainBump = finalizeLinearTexture(bbc, maxAnisotropy);
  const heartColor = finalizeColorTexture(hc, maxAnisotropy);
  const liverColor = finalizeColorTexture(lvc, maxAnisotropy);
  const kidneyColor = finalizeColorTexture(kc, maxAnisotropy);
  const boneColor = finalizeColorTexture(boc, maxAnisotropy);
  const boneBump = finalizeLinearTexture(bobc, maxAnisotropy);
  const shadowDisc = finalizeColorTexture(sc, maxAnisotropy);
  shadowDisc.wrapS = THREE.ClampToEdgeWrapping;
  shadowDisc.wrapT = THREE.ClampToEdgeWrapping;

  return {
    lungColor,
    lungBump,
    brainColor,
    brainBump,
    heartColor,
    liverColor,
    kidneyColor,
    boneColor,
    boneBump,
    shadowDisc,
    dispose: () => {
      lungColor.dispose();
      lungBump.dispose();
      brainColor.dispose();
      brainBump.dispose();
      heartColor.dispose();
      liverColor.dispose();
      kidneyColor.dispose();
      boneColor.dispose();
      boneBump.dispose();
      shadowDisc.dispose();
    },
  };
}
