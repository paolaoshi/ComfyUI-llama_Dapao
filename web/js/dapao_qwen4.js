import { app } from "../../../scripts/app.js";

// Change defaults only on an explicit selection. Restoring a saved graph must
// preserve manual CPU settings, text-only mode and persistent model caching.
const AUTO = "自动匹配（Qwen4）";
const typeFor = name => name === "DapaoLocalModelLoader" ? "Qwen4-VL" : "Qwen4";
const isQwen4 = name => /qwen[-_ ]?4(?!\d)/i.test(String(name).split(/[\\/]/).pop());
const widget = (node, ...names) => node.widgets?.find(w => names.includes(w.name));

function setChoice(w, value) {
    if (!w || w.value === value) return;
    const values = w.options?.values;
    if (Array.isArray(values) && !values.includes(value)) return;
    w.value = value;
}

function wire(node, name) {
    const model = widget(node, "🤖主模型", "🤖模型文件", "🤖本地模型文件");
    const family = widget(node, "🧬模型系列", "🔌对话处理器", "🔌本地对话处理器");
    const projector = widget(node, "🖼️视觉投影mmproj", "🖼️mmproj文件", "🖼️本地mmproj文件");
    const unload = widget(node, "🧹推理后卸载模型", "⚡推理后卸载模型");
    if (!model || !family || !projector || model._dapaoQwen4) return;
    model._dapaoQwen4 = true;
    const isLoader = name === "DapaoLocalModelLoader";
    const q4 = typeFor(name);
    let previous;
    const original = model.callback;
    model.callback = function (value, ...args) {
        const result = original?.call(this, value, ...args);
        if (app.configuringGraph) return result;
        if (isQwen4(value)) {
            if (family.value !== q4) {
                previous = [family.value, projector.value, unload?.value];
            }
            setChoice(family, q4);
            setChoice(projector, AUTO);
            setChoice(unload, true);
        } else if (family.value === q4) {
            const [priorFamily, priorProj, priorUnload] = previous ?? [];
            setChoice(family, priorFamily ?? (isLoader ? "Qwen3.8-VL" : "None"));
            setChoice(projector, priorProj ?? (isLoader ? "无" : "None"));
            if (priorUnload !== undefined) setChoice(unload, priorUnload);
            previous = undefined;
        }
        node.setDirtyCanvas?.(true, true);
        return result;
    };
}

app.registerExtension({
    name: "Dapao.Local.Qwen4",
    beforeRegisterNodeDef(nodeType, data) {
        if (data.category !== "🍭大炮-llama-cpp" || !data.input?.optional?.["🧠Qwen4推理强度"]) return;
        const original = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = original?.apply(this, args);
            wire(this, data.name);
            return result;
        };
    }
});
