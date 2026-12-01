import * as Switch from "@radix-ui/react-switch";
import { Plus, Trash } from "@phosphor-icons/react";
import { useState } from "react";
import { t } from "../i18n";
import { useRheniumStore } from "../store";

export function SkillsMemoryView() {
  const { lang, skills, memory, saveSkill, deleteSkill, addMemoryEntry, deleteMemoryEntry } = useRheniumStore();
  const copy = t(lang);

  const [skillName, setSkillName] = useState("");
  const [skillInst, setSkillInst] = useState("");
  const [memText, setMemText] = useState("");

  return (
    <div className="flex-1 overflow-y-auto p-6">
      <div className="max-w-5xl mx-auto grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Skills Column */}
        <section className="space-y-4">
          <div>
            <h2 className="text-base font-semibold m-0">{copy.skillsTitle}</h2>
            <p className="text-xs m-0 mt-0.5" style={{ color: "var(--text-muted)" }}>
              Reusable system instructions injected automatically into live local model prompts.
            </p>
          </div>

          <div
            className="p-4 rounded-2xl border space-y-2.5"
            style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
          >
            <input
              dir="auto"
              value={skillName}
              onChange={(e) => setSkillName(e.target.value)}
              placeholder="Skill title..."
              className="w-full text-xs px-3 py-2 rounded-lg border bg-transparent outline-none bidi-auto"
              style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)" }}
            />
            <textarea
              dir="auto"
              rows={3}
              value={skillInst}
              onChange={(e) => setSkillInst(e.target.value)}
              placeholder="Instruction for the local model..."
              className="w-full text-xs px-3 py-2 rounded-lg border bg-transparent outline-none resize-y bidi-auto"
              style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)" }}
            />
            <button
              type="button"
              onClick={() => {
                if (!skillName.trim() || !skillInst.trim()) return;
                void saveSkill({ name: skillName, instruction: skillInst, enabled: true });
                setSkillName("");
                setSkillInst("");
              }}
              className="px-3.5 py-2 rounded-lg text-xs font-medium flex items-center gap-1.5"
              style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
            >
              <Plus size={13} weight="bold" />
              <span>{copy.addSkill}</span>
            </button>
          </div>

          <div className="space-y-2">
            {skills.map((sk) => (
              <div
                key={sk.id}
                className="p-3.5 rounded-xl border space-y-1.5"
                style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)" }}
              >
                <div className="flex items-center justify-between gap-2">
                  <span dir="auto" className="text-sm font-medium bidi-auto">{sk.name}</span>
                  <div className="flex items-center gap-2">
                    <Switch.Root
                      checked={Boolean(sk.enabled)}
                      onCheckedChange={(checked) =>
                        void saveSkill({ id: sk.id, name: sk.name, instruction: sk.instruction, enabled: checked })
                      }
                      className="w-8 h-4.5 rounded-full relative transition-colors"
                      style={{ backgroundColor: sk.enabled ? "var(--primary)" : "var(--secondary)" }}
                    >
                      <Switch.Thumb
                        className="block w-3.5 h-3.5 rounded-full transition-transform translate-x-0.5 data-[state=checked]:translate-x-4"
                        style={{ backgroundColor: sk.enabled ? "var(--primary-fg)" : "var(--text-muted)" }}
                      />
                    </Switch.Root>
                    <button type="button" onClick={() => void deleteSkill(sk.id)} className="opacity-60 hover:opacity-100">
                      <Trash size={14} />
                    </button>
                  </div>
                </div>
                <p dir="auto" className="text-xs m-0 bidi-auto" style={{ color: "var(--text-muted)" }}>
                  {sk.instruction}
                </p>
              </div>
            ))}
          </div>
        </section>

        {/* Memory Column */}
        <section className="space-y-4">
          <div>
            <h2 className="text-base font-semibold m-0">{copy.memoryTitle}</h2>
            <p className="text-xs m-0 mt-0.5" style={{ color: "var(--text-muted)" }}>
              Persisted local facts in SQLite (`rhenium.db`). Auditable in Privacy Audit.
            </p>
          </div>

          <div className="flex gap-2">
            <input
              dir="auto"
              value={memText}
              onChange={(e) => setMemText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && memText.trim()) {
                  void addMemoryEntry(memText);
                  setMemText("");
                }
              }}
              placeholder="Add a durable memory entry..."
              className="flex-1 text-xs px-3 py-2 rounded-lg border bg-transparent outline-none bidi-auto"
              style={{ backgroundColor: "var(--surface-elevated)", borderColor: "var(--border-hairline)" }}
            />
            <button
              type="button"
              onClick={() => {
                if (!memText.trim()) return;
                void addMemoryEntry(memText);
                setMemText("");
              }}
              className="px-3.5 py-2 rounded-lg text-xs font-medium"
              style={{ backgroundColor: "var(--primary)", color: "var(--primary-fg)" }}
            >
              + {copy.addMemory}
            </button>
          </div>

          <div className="space-y-2">
            {memory.map((m) => (
              <div
                key={m.id}
                className="p-3 rounded-xl border flex items-start justify-between gap-2 text-xs"
                style={{ backgroundColor: "var(--bg)", borderColor: "var(--border-hairline)" }}
              >
                <span dir="auto" className="leading-relaxed bidi-auto">{m.content}</span>
                <button type="button" onClick={() => void deleteMemoryEntry(m.id)} className="opacity-60 hover:opacity-100 shrink-0">
                  <Trash size={14} />
                </button>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
