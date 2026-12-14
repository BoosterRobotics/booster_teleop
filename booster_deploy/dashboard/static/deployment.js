function installDeploymentControls() {
  const panel = document.querySelector('#deployment-controls');
  const choices = document.querySelector('#deployment-model');
  const launch = document.querySelector('#deployment-launch');
  const status = document.querySelector('#deployment-status');
  const logs = document.querySelector('#deployment-logs');
  let sending = false;
  let catalog = '';
  function update(state, teleopAvailable = false) {
    panel.hidden = !state && !teleopAvailable;
    document.querySelector('#deployment-choice').hidden = !state;
    launch.hidden = !state;
    status.hidden = !state;
    if (!state) {
      logs.parentElement.hidden = true;
      return;
    }
    const signature = JSON.stringify(state.profiles);
    if (signature !== catalog) {
      const previous = choices.value || state.selected || state.default;
      choices.replaceChildren();
      for (const profile of state.profiles) {
        const option = document.createElement('option');
        option.value = profile.key;
        option.textContent = profile.label + (profile.reason ? ` — ${profile.reason}` : '');
        option.disabled = !profile.available;
        choices.append(option);
      }
      choices.value = previous;
      if (!choices.selectedOptions[0] || choices.selectedOptions[0].disabled) {
        choices.value = state.profiles.find(profile => profile.available)?.key || '';
      }
      catalog = signature;
    }
    const editable = state.can_launch && !sending;
    choices.disabled = !editable;
    launch.disabled = !editable || !choices.value;
    launch.textContent = state.phase === 'failed' ? '重试部署' : '启动部署';
    const labels = {waiting_robot: '等待机器人连接此控制台', idle: '选择模型后启动部署',
      starting: '正在部署，请勿重复启动', running: `已部署 · 启动模型 ${state.selected}`, failed: '部署失败'};
    status.textContent = (state.mode === 'vla' ? 'VLA · ' : `遥操 / 数采 · ${state.input_source.toUpperCase()} · `)
      + (state.error || labels[state.phase] || state.phase)
      + (!state.robot_connected && state.phase !== 'waiting_robot' ? ' · 机器人连接已中断' : '');
    logs.textContent = (state.logs || []).join('\n');
    logs.parentElement.hidden = !logs.textContent;
  }
  launch.onclick = async () => {
    sending = true;
    launch.disabled = true;
    choices.disabled = true;
    try {
      const response = await fetch('/api/deployment/launch', {method: 'POST',
        headers: {'Content-Type': 'application/json'}, body: JSON.stringify({model: choices.value})});
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || '启动失败');
      sending = false;
      update(result);
    } catch (error) {
      status.textContent = error.message;
      sending = false;
      launch.disabled = false;
      choices.disabled = false;
    }
  };
  return {update};
}
