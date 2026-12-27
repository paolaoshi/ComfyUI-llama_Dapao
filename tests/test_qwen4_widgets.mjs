import { readFileSync } from "node:fs";
import { strict as assert } from "node:assert";
import vm from "node:vm";

let extension;
const app = { registerExtension(value) { extension = value; } };
const script = readFileSync(new URL("../web/js/dapao_qwen4.js", import.meta.url), "utf8");
vm.runInNewContext(script.replace(/^import\s+.*?;\s*/, ""), {app});
for (const [nodeName, model, family, proj, unload, prev, next] of [
    ["DapaoLocalModelLoader", "🤖主模型", "🧬模型系列", "🖼️视觉投影mmproj", "🧹推理后卸载模型", "Qwen3.5-VL", "Qwen4-VL"],
    ["Dapao_LlamaChat", "🤖模型文件", "🔌对话处理器", "🖼️mmproj文件", "⚡推理后卸载模型", "Qwen3.8", "Qwen4"],
    ["DapaoLocalVisualStylePromptNode", "🤖本地模型文件", "🔌本地对话处理器", "🖼️本地mmproj文件", null, "Qwen3.8", "Qwen4"],
]) {
    class Node {
        onNodeCreated() {
            this.widgets = [{name:model}, {name:family, value:prev}, {name:proj, value:"old.gguf"}];
            if (unload) this.widgets.push({name:unload, value:false});
        }
    }
    extension.beforeRegisterNodeDef(Node,{name:nodeName,category:"🍭大炮-llama-cpp",
        input:{optional:{"🧠Qwen4推理强度": []}}});
    const node = new Node();
    node.onNodeCreated();
    const [file, processor, mmproj, release] = node.widgets;
    app.configuringGraph = true;
    file.callback("Qwen4.gguf");
    assert.equal(processor.value,prev);
    assert.equal(mmproj.value,"old.gguf");
    app.configuringGraph = false;
    file.callback("Qwen4-REAP-20B\\qwen4-35b-a3b-reap-20b-12gb-iq4_xs.gguf");
    assert.equal(processor.value,next);
    assert.equal(mmproj.value,"自动匹配（Qwen4）");
    if (release) assert.equal(release.value,true);
    file.callback("old.gguf");
    assert.equal(processor.value,prev);
    assert.equal(mmproj.value,"old.gguf");
    if (release) assert.equal(release.value,false);
}
console.log("Qwen4 selection, previous settings and graph restore passed");
