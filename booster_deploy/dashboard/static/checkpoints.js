window.installCheckpointMenu = function ({container, catalogUrl, controlUrl, canSwitch = () => true, onBusy = () => {}, onChanged = () => {}}) {
  container.innerHTML = '<label>Checkpoint <select aria-label="Checkpoint"></select></label> <button type="button" disabled>切换模型</button> <span class="muted"></span>';
  const choice = container.querySelector('select');
  const button = container.querySelector('button');
  const status = container.querySelector('span');
  let catalog = null, busy = false, polling = false, selectedCurrent = null, noticeUntil = 0;
  function render() {
    const allowed = catalog?.switch_allowed && canSwitch() && !busy;
    choice.disabled = !allowed;
    const row = catalog?.checkpoints.find(item => item.key === choice.value);
    button.disabled = !allowed || !row?.selectable || row.current;
  }
  async function refresh() {
    if (polling || busy) { render(); return; }
    polling = true;
    try {
      const response = await fetch(catalogUrl, {cache: 'no-store', signal: AbortSignal.timeout(5000)});
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || '读取 checkpoint 失败');
      catalog = result;
      const previous = choice.value;
      choice.replaceChildren();
      if (!catalog.current) {
        const option = document.createElement('option');
        option.value = ''; option.textContent = '当前模型 / 自定义'; option.disabled = true; choice.append(option);
      }
      for (const profile of catalog.checkpoints) {
        const option = document.createElement('option');
        option.value = profile.key; option.disabled = !profile.selectable;
        option.textContent = profile.label + (profile.current ? '（当前）' : '') + (profile.reason ? ' — ' + profile.reason : '');
        choice.append(option);
      }
      choice.value = selectedCurrent === catalog.current && catalog.checkpoints.some(item => item.key === previous)
        ? previous : (catalog.current || '');
      selectedCurrent = catalog.current;
      if (Date.now() >= noticeUntil) status.textContent = catalog.reason || 'Walking 下切换；确认后重启策略，保持 Walking。';
    } catch (error) {
      catalog = null;
      status.textContent = error.message;
    } finally { polling = false; render(); }
  }
  choice.onchange = render;
  button.onclick = async () => {
    render();
    if (button.disabled) return;
    const row = catalog.checkpoints.find(item => item.key === choice.value);
    if (!confirm('确认机器人处于 Walking 且已获得支撑，切换到 ' + row.label + '？\n切换后保持 Walking，请检查状态后手动进入遥操。')) return;
    busy = true; onBusy(true); render();
    status.textContent = '正在停止旧策略、排空数据、调整服务并启动所选模型…';
    try {
      const response = await fetch(controlUrl, {method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({action: 'switch_checkpoint', checkpoint: row.key, ack_supported: true}),
        signal: AbortSignal.timeout(65000)});
      const result = await response.json();
      if (!response.ok || !result.ok) throw new Error(result.error || '切换失败');
      status.textContent = result.detail || '已请求切换，等待新策略就绪；请手动进入遥操。';
      onChanged(result);
    } catch (error) { status.textContent = error.message; }
    finally { busy = false; noticeUntil = Date.now() + 6000; onBusy(false); refresh(); }
  };
  refresh();
  const timer = setInterval(refresh, 3000);
  return {refresh, close: () => clearInterval(timer)};
};
