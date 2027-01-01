/**
 * 跨機通行標記頁面。
 *
 * 產出的是離線評估的 ground truth：「這台車在上游出現，之後在下游出現」。
 * 只標確定的即可 —— 評估端把「雙方都不是標記車輛」的接續歸為不計分，
 * 因此漏標不會被算成誤配。但這也表示算出來的是**簡單案例的接續率**。
 *
 * 每點一下就立刻在右側顯示點擊處的裁切縮圖：先前的校正工具因為看不到
 * 自己點了什麼而難以使用，這裡刻意把「點到的東西」變成第一等的回饋。
 *
 * 座標一律存成 0~1 的比例，不存像素 —— 標記用的是降版素材（目前 960 px），
 * 評估跑的是 1920 px 原始素材，存像素會對不上。
 *
 * 兩支共用一條時間軸（見 _buildTimeline）：各自的幀數與起始時刻都不同，
 * 用各自的張數當索引會讓「第 N 張」在兩支指到不同瞬間。
 */
(function () {
  'use strict';

  const THUMB_CROP = 0.22;      // 裁切邊長佔畫面寬度的比例
  const THUMB_PX = 152;
  const PREFETCH = 4;           // 前後預載張數，讓翻頁不閃爍
  const FAST_STEP = 10;
  const BUCKET_MS = 500;        // 時間軸刻度，與降版取樣一致
  const OFF_SYNC_MS = 400;      // 該支在這一刻沒有幀、只能拿鄰近幀頂替的容忍值

  let manifest = null;
  let camera = null;
  let timeline = [];            // 兩支共用的時間軸
  let cursor = 0;               // timeline 索引 —— **兩支共用**
  let pending = null;           // 已標上游、等下游
  let pairs = [];
  let storageKey = '';
  let seq = 0;                  // id 序號 —— 兩台車同時通行時時戳會一樣，光靠時戳會撞號
  let saveFailed = false;       // localStorage 溢出。靜默失敗會讓整份標記在關頁時消失
  let filterCurrent = true;     // 右側只列出標在目前這張的對

  const el = {
    status: document.getElementById('status'),
    tabs: document.getElementById('tabs'),
    pos: document.getElementById('pos'),
    wrap: document.getElementById('wrap'),
    frame: document.getElementById('frame'),
    slider: document.getElementById('slider'),
    time: document.getElementById('time'),
    pairs: document.getElementById('pairs'),
    count: document.getElementById('count'),
    filter: document.getElementById('filter'),
  };

  const _frameUrl = (cam, ms) => `${cam}/${String(ms).padStart(8, '0')}.jpg`;
  const _secs = (ms) => `${(ms / 1000).toFixed(1)} s`;

  /**
   * 建立兩支共用的時間軸。
   *
   * 兩支的幀數與起始時刻都不一樣，若各自用自己的張數當索引，切換攝影機時
   * 「第 73 張」在兩支根本不是同一個瞬間 —— 逐張比對共視車輛時這會直接誤導人。
   *
   * 因此以固定 0.5 秒為刻度建一條共用時間軸，每一格記下兩支各自最接近的那張。
   * 索引相同即時刻相同，切換攝影機不會跑掉。
   */
  const _buildTimeline = () => {
    let end = 0;
    for (const cam of manifest.cameras) {
      const list = manifest.frames[cam];
      end = Math.max(end, list[list.length - 1]);
    }
    const pos = {};
    for (const cam of manifest.cameras) pos[cam] = 0;

    timeline = [];
    for (let want = 0; want <= end; want += BUCKET_MS) {
      const slot = { ms: want, frames: {} };
      for (const cam of manifest.cameras) {
        const list = manifest.frames[cam];
        // 單向掃描：want 遞增，指標只要「越走越近」就前進
        while (pos[cam] + 1 < list.length
               && Math.abs(list[pos[cam] + 1] - want)
                  <= Math.abs(list[pos[cam]] - want)) {
          pos[cam] += 1;
        }
        slot.frames[cam] = list[pos[cam]];
      }
      timeline.push(slot);
    }
  };

  /** 以點擊處為中心裁一張縮圖。回 data URL。 */
  const _thumb = (img, fx, fy) => {
    const side = Math.round(img.naturalWidth * THUMB_CROP);
    const cx = fx * img.naturalWidth;
    const cy = fy * img.naturalHeight;
    const canvas = document.createElement('canvas');
    canvas.width = THUMB_PX;
    canvas.height = THUMB_PX;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, THUMB_PX, THUMB_PX);
    ctx.drawImage(img, cx - side / 2, cy - side / 2, side, side,
                  0, 0, THUMB_PX, THUMB_PX);
    // 十字標出點擊點，避免縮圖裡有多台車時分不出標的是哪一台
    ctx.strokeStyle = '#e8b13a';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(THUMB_PX / 2, THUMB_PX / 2 - 16);
    ctx.lineTo(THUMB_PX / 2, THUMB_PX / 2 - 5);
    ctx.moveTo(THUMB_PX / 2, THUMB_PX / 2 + 5);
    ctx.lineTo(THUMB_PX / 2, THUMB_PX / 2 + 16);
    ctx.moveTo(THUMB_PX / 2 - 16, THUMB_PX / 2);
    ctx.lineTo(THUMB_PX / 2 - 5, THUMB_PX / 2);
    ctx.moveTo(THUMB_PX / 2 + 5, THUMB_PX / 2);
    ctx.lineTo(THUMB_PX / 2 + 16, THUMB_PX / 2);
    ctx.stroke();
    return canvas.toDataURL('image/jpeg', 0.8);
  };

  /**
   * 存回 localStorage。縮圖是 data URL，標到上百對就可能撞到容量上限，
   * 而 setItem 溢出是丟例外不是回傳失敗 —— 沒接住就會靜默停止存檔，
   * 關掉瀏覽器整份標記消失。溢出時要讓人立刻看到並先匯出。
   */
  const _save = () => {
    try {
      localStorage.setItem(storageKey, JSON.stringify(pairs));
      saveFailed = false;
    } catch (err) {
      console.error('存檔失敗', err);
      saveFailed = true;
    }
  };

  const _setStatus = (text, cls) => {
    el.status.textContent = text;
    el.status.className = cls || '';
  };

  const _refreshStatus = () => {
    if (saveFailed) {
      _setStatus('⚠ 瀏覽器儲存空間已滿，標記無法自動保存 —— '
                 + '請立刻按「匯出 JSON」，否則關掉頁面會全部消失', 'pending');
    } else if (pending) {
      _setStatus(`已標 ${pending.camera} @ ${_secs(pending.ms)}　→　`
                 + `請切到另一支找同一台車，點它完成配對（Esc 取消）`, 'pending');
    } else if (pairs.length) {
      _setStatus(`已標 ${pairs.length} 對　—　看到跨機通行的車就點它，`
                 + `不確定的不要標`, 'done');
    } else {
      _setStatus('看到一台車進入畫面，點它一下，再到另一支找同一台車點它', '');
    }
  };

  /**
   * 兩支都預載 —— 使用者會頻繁切換攝影機比對同一時刻。
   *
   * 除了相鄰幾張，也預載 Shift 跳躍的落點：實際標記時多半是一次跳 10 張
   * （5 秒，足以換一批車），只預載鄰近張等於每次跳躍都要等圖。
   */
  const _prefetch = () => {
    const offsets = [];
    for (let d = -PREFETCH; d <= PREFETCH; d += 1) offsets.push(d);
    offsets.push(-FAST_STEP, FAST_STEP, -FAST_STEP + 1, FAST_STEP + 1);
    for (const d of offsets) {
      const slot = timeline[cursor + d];
      if (!slot) continue;
      for (const cam of manifest.cameras) {
        new Image().src = _frameUrl(cam, slot.frames[cam]);
      }
    }
  };

  const _show = () => {
    const slot = timeline[cursor];
    const ms = slot.frames[camera];
    el.frame.src = _frameUrl(camera, ms);
    el.slider.max = String(timeline.length - 1);
    el.slider.value = String(cursor);
    el.time.textContent = `${camera}　實際幀 ${_secs(ms)}`;

    // 2 fps 之下相鄰兩張的畫面差異可能很小，光看影像分不出到底有沒有換。
    // 張數必須大、必須永遠在畫面上，而且換張時要有看得見的變化。
    el.pos.replaceChildren();
    el.pos.appendChild(document.createTextNode(`第 ${cursor + 1} 張`));
    const total = document.createElement('small');
    // 顯示時間軸的時刻而非該幀的時戳：兩支共用同一個索引與同一個時刻
    let note = `　/ ${timeline.length}　${_secs(slot.ms)}`;
    if (Math.abs(ms - slot.ms) > OFF_SYNC_MS) {
      // 該支這一刻缺幀，只能拿鄰近幀頂替 —— 不講出來會被誤認成同一瞬間
      note += `　⚠ ${camera} 此刻缺幀，顯示 ${_secs(ms)}`;
    }
    total.textContent = note;
    el.pos.appendChild(total);
    el.pos.classList.add('bump');
    window.setTimeout(() => el.pos.classList.remove('bump'), 160);

    for (const tab of el.tabs.children) {
      if (!tab.dataset.camera) continue;
      tab.classList.toggle('active', tab.dataset.camera === camera);
    }
    // 未完成的那一半若在本支，把標記畫回去，讓人看得到自己剛才點在哪
    const old = el.wrap.querySelector('.mark');
    if (old) old.remove();
    if (pending && pending.camera === camera && pending.index === cursor) {
      const mark = document.createElement('div');
      mark.className = 'mark';
      mark.style.left = `${pending.x * 100}%`;
      mark.style.top = `${pending.y * 100}%`;
      el.wrap.appendChild(mark);
    }
    _renderPairs();      // 過濾是依目前這張，換張就得重列
    _prefetch();
  };

  const _step = (delta) => {
    cursor = Math.min(timeline.length - 1, Math.max(0, cursor + delta));
    _show();
  };

  const _switchTo = (cam) => {
    if (!manifest.frames[cam]) return;
    camera = cam;
    _show();
  };

  const _thumbEl = (side) => {
    const img = document.createElement('img');
    img.src = side.thumb;            // 用屬性賦值，不碰 innerHTML
    img.alt = `${side.camera} ${_secs(side.ms)}`;
    img.title = `${side.camera} ${_secs(side.ms)}`;
    return img;
  };

  /**
   * 未完成的那一半也要畫出來，而且畫在最上面。
   *
   * 這是這個工具存在的理由：先前的校正工具讓人「完全不知道自己點了什麼」，
   * 就是因為點下去之後沒有任何看得見的回饋。點完上游會自動切到下游，
   * 畫面上的圓圈標記就看不到了 —— 若清單也不顯示，等於什麼都沒有。
   */
  const _pendingRow = () => {
    const row = document.createElement('div');
    row.className = 'pair half';
    row.appendChild(_thumbEl(pending));

    const blank = document.createElement('div');
    blank.className = 'blank';
    blank.textContent = '?';
    blank.title = '還沒在另一支標到同一台車';
    row.appendChild(blank);

    const meta = document.createElement('div');
    meta.className = 'meta';
    const head = document.createElement('b');
    head.textContent = `${pending.camera} @ ${_secs(pending.ms)}`;
    meta.appendChild(head);
    meta.appendChild(document.createTextNode('這是您剛點的車，'));
    meta.appendChild(document.createElement('br'));
    meta.appendChild(document.createTextNode('請在另一支找到它再點一次'));
    row.appendChild(meta);

    const cancel = document.createElement('button');
    cancel.className = 'del';
    cancel.dataset.action = 'cancel';
    cancel.textContent = '✕';
    cancel.title = '取消這一半（Esc）';
    row.appendChild(cancel);
    return row;
  };

  const _pairRow = (pair) => {
    const row = document.createElement('div');
    row.className = 'pair';
    row.appendChild(_thumbEl(pair.from));
    row.appendChild(_thumbEl(pair.to));

    const meta = document.createElement('div');
    meta.className = 'meta';
    const head = document.createElement('b');
    head.textContent = `${pair.from.camera} → ${pair.to.camera}`;
    meta.appendChild(head);
    meta.appendChild(document.createTextNode(
      `${_secs(pair.from.ms)} → ${_secs(pair.to.ms)}`));
    meta.appendChild(document.createElement('br'));
    meta.appendChild(document.createTextNode(
      `過渡 ${((pair.to.ms - pair.from.ms) / 1000).toFixed(1)} s`));
    row.appendChild(meta);

    const del = document.createElement('button');
    del.className = 'del';
    del.dataset.action = 'del';
    del.dataset.id = pair.id;
    del.textContent = '✕';
    del.title = '刪除這一對';
    row.appendChild(del);
    return row;
  };

  /**
   * 這一對是否有一端落在目前這一格時間上。
   *
   * 比對的是時間軸這一格、不是目前這支 —— 兩支共用索引，同一格就是同一瞬間，
   * 因此切換攝影機時右側列出的內容不會變，人才對得起來。
   */
  const _onThisFrame = (pair) => {
    const slot = timeline[cursor];
    return pair.from.ms === slot.frames[pair.from.camera]
        || pair.to.ms === slot.frames[pair.to.camera];
  };

  /**
   * 逐張標共視車輛時，清單若堆著全部標記，就分不清這張標了幾台。
   * 因此預設只列出「有一端落在目前這張」的對，總數另外顯示。
   */
  const _renderPairs = () => {
    el.pairs.replaceChildren();
    const shown = filterCurrent ? pairs.filter(_onThisFrame) : pairs;

    el.count.textContent = filterCurrent
      ? `這張 ${shown.length} 對` : `全部 ${pairs.length} 對`;
    const sub = document.createElement('small');
    sub.textContent = filterCurrent
      ? `全部 ${pairs.length} 對` : '（未過濾）';
    el.count.appendChild(sub);
    el.filter.classList.toggle('on', filterCurrent);

    if (pending) el.pairs.appendChild(_pendingRow());
    for (const pair of shown) el.pairs.appendChild(_pairRow(pair));

    if (!pending && !shown.length) {
      const empty = document.createElement('div');
      empty.id = 'empty';
      empty.textContent = filterCurrent
        ? '這張畫面還沒有標記。點畫面上的車開始標。'
        : '還沒有任何標記。';
      el.pairs.appendChild(empty);
    }
  };

  const _onFrameClick = (event) => {
    const rect = el.frame.getBoundingClientRect();
    const fx = (event.clientX - rect.left) / rect.width;
    const fy = (event.clientY - rect.top) / rect.height;
    if (fx < 0 || fx > 1 || fy < 0 || fy > 1) return;

    const hit = {
      camera,
      index: cursor,
      ms: timeline[cursor].frames[camera],
      x: fx,
      y: fy,
      thumb: _thumb(el.frame, fx, fy),
    };

    if (!pending || hit.camera === pending.camera) {
      // 同一支再點一次視為修正位置，不視為配對 —— 兩次都在同一支沒有意義
      const isFirst = !pending;
      pending = hit;
      _renderPairs();          // 立刻讓人看到自己點到的東西
      _refreshStatus();
      // 切到另一支找同一台車。時間軸共用，切過去就是同一瞬間，不必移動游標
      const other = manifest.cameras.find((c) => c !== camera);
      if (isFirst && other) _switchTo(other);
      else _show();
      return;
    }

    seq += 1;
    const scanning = pending.camera;
    pairs.unshift({          // 最新的排最上面，人才看得到剛才那一對成立了
      id: `p${seq}-${pending.camera}${pending.ms}`,
      from: pending,
      to: hit,
    });
    pending = null;
    _save();
    _renderPairs();
    _refreshStatus();
    // 切回原本在掃描的那一支，繼續往後找下一台
    _switchTo(scanning);
  };

  const _export = () => {
    const payload = {
      clip: manifest.clip,
      note: '座標為 0~1 比例；只含人工確定的跨機通行',
      pairs: pairs.map((p) => ({
        id: p.id,
        from: { camera: p.from.camera, ms: p.from.ms, x: p.from.x, y: p.from.y },
        to: { camera: p.to.camera, ms: p.to.ms, x: p.to.x, y: p.to.y },
        transit_ms: p.to.ms - p.from.ms,
      })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)],
                          { type: 'application/json' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = `ground_truth_${manifest.clip}.json`;
    link.click();
    URL.revokeObjectURL(link.href);
  };

  const _onAction = (event) => {
    const target = event.target.closest('[data-action]');
    if (!target) return;
    const { action } = target.dataset;
    if (action === 'prev') _step(-1);
    else if (action === 'next') _step(1);
    else if (action === 'export') _export();
    else if (action === 'filter') {
      filterCurrent = !filterCurrent;
      _renderPairs();
    } else if (action === 'cancel') {
      pending = null;
      _renderPairs();
      _refreshStatus();
      _show();
    } else if (action === 'del') {
      pairs = pairs.filter((p) => p.id !== target.dataset.id);
      _save();
      _renderPairs();
      _refreshStatus();
    } else if (action === 'clear') {
      if (!window.confirm(`確定清除全部 ${pairs.length} 對標記？`)) return;
      pairs = [];
      pending = null;
      _save();
      _renderPairs();
      _refreshStatus();
      _show();
    }
  };

  const _onKey = (event) => {
    if (event.key === 'ArrowLeft') _step(event.shiftKey ? -FAST_STEP : -1);
    else if (event.key === 'ArrowRight') _step(event.shiftKey ? FAST_STEP : 1);
    else if (event.key === 'Escape') {
      pending = null;
      _renderPairs();
      _refreshStatus();
      _show();
    } else if (event.key === 'Tab') {
      const other = manifest.cameras.find((c) => c !== camera);
      if (other) _switchTo(other);
    } else return;
    event.preventDefault();
  };

  const _setupTabs = () => {
    for (const cam of manifest.cameras) {
      const tab = document.createElement('button');
      tab.className = 'camtab';
      tab.dataset.camera = cam;
      tab.textContent = cam;
      tab.addEventListener('click', () => _switchTo(cam));
      // 插在位置顯示之前 —— #pos 靠 margin-left:auto 貼在最右邊
      el.tabs.insertBefore(tab, el.pos);
    }
  };

  const init = async () => {
    const response = await fetch('manifest.json');
    manifest = await response.json();
    storageKey = `lpss-label-${manifest.clip}`;

    _buildTimeline();
    cursor = 0;
    camera = manifest.cameras[0];

    const saved = localStorage.getItem(storageKey);
    if (saved) {
      try {
        pairs = JSON.parse(saved);
      } catch (err) {
        console.error('無法讀回先前的標記', err);
      }
    }
    // 序號要接在既有最大值之後，不能用 pairs.length —— 刪過任一對就會重複發號
    for (const pair of pairs) {
      const n = Number(/^p(\d+)-/.exec(pair.id)?.[1]);
      if (Number.isFinite(n)) seq = Math.max(seq, n);
    }

    _setupTabs();
    document.addEventListener('click', _onAction);
    document.addEventListener('keydown', _onKey);
    el.frame.addEventListener('click', _onFrameClick);
    el.slider.addEventListener('input', () => {
      cursor = Number(el.slider.value);
      _show();
    });

    _renderPairs();
    _refreshStatus();
    _show();
  };

  document.addEventListener('DOMContentLoaded', () => {
    init().catch((err) => {
      _setStatus(`載入失敗：${err.message}`, '');
      console.error(err);
    });
  });
}());
