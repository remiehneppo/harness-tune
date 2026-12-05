import { createHash } from "node:crypto";
import { writeSync } from "node:fs";

const expected = JSON.parse(process.env.DAILY_MCP_TOOLS);
const toolSelection = JSON.parse(process.env.DAILY_TOOL_SELECTION);
const modelSelection = JSON.parse(process.env.DAILY_PI_MODEL);
const probe = process.env.DAILY_PROBE === "1";
const hash = (text) => createHash("sha256").update(text).digest("hex");

function emit(record) {
    writeSync(1, JSON.stringify(record) + "\n");
}

export default function (pi) {
    let promptOptions;
    const enforce = () => {
        const active = pi.getActiveTools();
        const registered = pi.getAllTools().filter(
            (tool) => tool.name.startsWith("mcp__") || tool.sourceInfo?.source === "mcp",
        );
        const unexpectedServers = pi.getMcpServers();
        const visible = registered.filter((tool) => tool.exposure !== "hidden");
        const invalid = visible.some((tool) =>
            !expected.includes(tool.name) || tool.exposure !== "direct" ||
            tool.annotations?.readOnlyHint !== true || tool.annotations?.destructiveHint === true
        );
        if (invalid || unexpectedServers.length || active.includes("codemode") || expected.some(
            (name) => !active.includes(name) || !visible.some((tool) => tool.name === name),
        ) || active.some((name) => name.startsWith("mcp__") && !expected.includes(name))) {
            writeSync(2, "Daily Pi MCP policy violation: " + JSON.stringify({
                expected, active, registered: registered.map(({name, exposure, annotations}) =>
                    ({name, exposure, annotations})),
            }) + "\n");
            process.exit(78);
        }
    };

    pi.on("before_agent_start", (event) => {
        promptOptions = event.systemPromptOptions;
    });

    async function inspect(ctx) {
        enforce();
        const model = [ctx.model?.provider, ctx.model?.id, pi.getThinkingLevel()];
        if (JSON.stringify(model) !== JSON.stringify(modelSelection)) {
            throw new Error("Pi changed the frozen provider, model or thinking level.");
        }
        if (toolSelection && JSON.stringify(pi.getActiveTools().sort()) !==
                JSON.stringify([...toolSelection].sort())) {
            writeSync(2, "Pi did not activate exactly the requested candidate tools. " +
                JSON.stringify({requested: toolSelection, active: pi.getActiveTools()}) + "\n");
            process.exit(79);
        }
        if (!probe) {
            emit({ type: "daily_runtime_ready" });
            return;
        }
        // The CLI supplies the effective prompt and tool state. The SDK resource loader
        // inventories discovered extensions, including extensions with no tools or commands.
        const { DefaultResourceLoader, SettingsManager } = await import(process.env.DAILY_PI_SDK);
        const { builtInExtensions } = await import(process.env.DAILY_PI_BUILTINS);
        const { buildSystemPrompt } = await import(process.env.DAILY_PI_PROMPT_API);
        const cwd = ctx.cwd;
        const agentDir = process.env.PI_CODING_AGENT_DIR;
        const settingsManager = SettingsManager.create(cwd, agentDir, {
            projectTrusted: ctx.isProjectTrusted(),
        });
        const loader = new DefaultResourceLoader({
            cwd, agentDir, settingsManager, extensionFactories: builtInExtensions,
            disabledBuiltinExtensions: expected.length ? [] : ["mcp"],
        });
        await loader.reload();
        const extensions = loader.getExtensions();
        if (extensions.errors.length) {
            writeSync(2, JSON.stringify(extensions.errors) + "\n");
            process.exit(78);
        }
        const systemPrompt = ctx.getSystemPrompt();
        let comparablePrompt = systemPrompt;
        if (expected.length) {
            const options = {...promptOptions, selectedTools: pi.getActiveTools()};
            const rendered = buildSystemPrompt(options);
            if (systemPrompt !== rendered) {
                throw new Error("Cannot account for selected MCP changes in the effective system prompt.");
            }
            options.selectedTools = options.selectedTools.filter((tool) => !expected.includes(tool));
            options.sections = {...options.sections};
            delete options.sections.mcp_servers;
            comparablePrompt = buildSystemPrompt(options);
        }
        emit({
            type: "daily_runtime_probe",
            model: ctx.model?.id,
            provider: ctx.model?.provider,
            thinking: pi.getThinkingLevel(),
            tools: pi.getActiveTools().sort(),
            available_tools: pi.getAllTools().filter((tool) => tool.exposure !== "hidden")
                .map((tool) => tool.name).sort(),
            tool_definitions: pi.getAllTools().filter((tool) =>
                pi.getActiveTools().includes(tool.name)
            ).map((tool) => ({name: tool.name, sha256: hash(JSON.stringify(tool))}))
                .sort((a, b) => a.name.localeCompare(b.name)),
            skills: promptOptions.skills.map(({name, filePath, description}) => ({name, filePath, description})),
            extensions: extensions.extensions.map((extension) => extension.path),
            prompts: loader.getPrompts().prompts.map(({name, filePath}) => ({name, filePath})),
            commands: pi.getCommands().map(({name, source, sourceInfo}) => ({name, source, sourceInfo})),
            system_prompt_sha256: hash(systemPrompt),
            system_prompt_without_mcp_sha256: hash(comparablePrompt),
        });
        process.exit(0);
    }

    pi.on("agent_start", async (_event, ctx) => {
        try {
            await inspect(ctx);
        } catch (error) {
            writeSync(2, "Daily Pi inspection failed: " + String(error) + "\n");
            process.exit(78);
        }
    });
    pi.on("before_provider_request", enforce);
    pi.on("tool_call", enforce);
}
