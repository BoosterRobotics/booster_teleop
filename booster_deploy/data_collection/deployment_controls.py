"""Recording-independent model controls for the inference dashboard."""

from pathlib import Path

from booster_deploy.data_collection.console_deployment import (
    ConsoleDeployment,
    DeploymentConflict,
)

STYLE = """
#deployment-controls { margin: 12px 12px 0; padding: 18px 20px; border: 2px solid #65ddad;
  background: linear-gradient(135deg, #163a30, #10261f); box-shadow: 0 4px 18px #0004; }
.deployment-heading { display: flex; align-items: center; justify-content: space-between;
  gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
#deployment-controls h2 { margin: 0; padding: 0; border: 0; background: none;
  color: #edfff7; font-size: 21px; }
.deployment-heading p { margin: 5px 0 0; color: #c0dccf; font-size: 14px; }
.deployment-mode { padding: 5px 10px; border: 1px solid #487d68; border-radius: 20px;
  color: #b9e8d3; font-size: 12px; }
.deployment-fields { display: flex; align-items: end; gap: 12px; flex-wrap: wrap; }
#deployment-choice { display: grid; gap: 6px; flex: 1 1 280px; color: #ddf4e8;
  font-size: 14px; font-weight: 700; }
#deployment-model { width: 100%; min-height: 46px; padding: 10px 12px; border: 1px solid #80d9b2;
  border-radius: 7px; background: #071b13; color: #f1fff8; font: 16px system-ui; }
#deployment-launch { min-height: 46px; padding: 10px 28px; border: 1px solid #80f0bf;
  border-radius: 7px; background: #65ddad; color: #092819; font: 700 16px system-ui; cursor: pointer; }
#deployment-launch:disabled { opacity: .55; cursor: not-allowed; }
#deployment-controls :is(select, button):focus-visible { outline: 3px solid #fff; outline-offset: 3px; }
.deployment-message { margin-top: 12px; color: #c8e6d8; font-size: 14px; overflow-wrap: anywhere; }
#deployment-logs { max-height: 220px; overflow: auto; white-space: pre-wrap; }
@media (max-width: 640px) {
  #deployment-controls { padding: 16px; }
  #deployment-choice { flex-basis: 100%; }
  #deployment-launch { width: 100%; }
}
"""

PANEL = """<section class="panel" id="deployment-controls" aria-labelledby="deployment-title">
<div class="deployment-heading">
  <div><h2 id="deployment-title">部署模型</h2><p>先选择模型，再点击「启动部署」。</p></div>
  <span class="deployment-mode">仅部署 · 未开启录制</span>
</div>
<div class="deployment-fields">
  <label id="deployment-choice">模型 <select id="deployment-model" aria-label="部署模型" disabled>
    <option value="">等待机器人连接...</option>
  </select></label>
  <button id="deployment-launch" type="button" disabled>启动部署</button>
</div>
<div class="deployment-message">
  <span id="deployment-status" role="status">正在连接部署控制台...</span>
  <details hidden><summary>部署日志</summary><pre id="deployment-logs"></pre></details>
</div>
</section>"""

SCRIPT = """<script src="/deployment.js"></script><script>
const deploymentControls = installDeploymentControls();
async function refreshDeployment() {
  try {
    const response = await fetch('/api/deployment', {cache: 'no-store'});
    if (!response.ok) throw new Error('Deployment console unavailable');
    deploymentControls.update(await response.json());
  } catch (error) {
    document.querySelector('#deployment-status').textContent = String(error);
    document.querySelector('#deployment-launch').disabled = true;
  }
}
setInterval(refreshDeployment, 500);
refreshDeployment();
</script>"""


class VlaDeploymentControls:
    conflict_error = DeploymentConflict

    def __init__(self, root):
        self.root = Path(root)
        self.deployment = ConsoleDeployment(root=self.root, remote=True)

    def page(self, page):
        return (
            page.replace("</style>", STYLE + "</style>", 1)
            .replace("</header>", "</header>" + PANEL, 1)
            .replace("</body>", SCRIPT + "</body>", 1)
        )

    def javascript(self):
        return (self.root / "booster_deploy/dashboard/static/deployment.js").read_bytes()

    def snapshot(self, status):
        token = status.get("token", {})
        self.deployment.observe({"policy": {"age_ms": token.get("age_ms")}})
        return self.deployment.snapshot()

    def request(self, path, body):
        if path == "/api/deployment/robot":
            return self.deployment.robot_request(body)
        return self.deployment.launch(body.get("model"), console_mode="teleop")
