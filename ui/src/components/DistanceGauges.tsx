import { For, Show } from "solid-js";

export interface ClassGauge {
  classId: number;
  label: string;
  distance: number;
  active: boolean;
}

interface DistanceGaugesProps {
  gauges: ClassGauge[];
  oodThreshold: number;
  bestClassId: number;
  isUnknown: boolean;
}

export function DistanceGauges(props: DistanceGaugesProps) {
  const oodPercent = () => Math.min(100, Math.max(0, (props.oodThreshold / 0.6) * 100));

  return (
    <div class="gauge-list">
      <Show
        when={props.gauges.some((g) => g.active)}
        fallback={
          <div style={{ color: "var(--muted)", "font-size": "12px" }}>
            No prototypes taught yet — click <strong>Teach Pattern (1-Shot)</strong> while streaming.
          </div>
        }
      >
        <For each={props.gauges.filter((g) => g.active)}>
          {(g) => {
            const pct = () => Math.min(100, Math.max(2, (g.distance / 0.6) * 100));
            const isMatch = () => !props.isUnknown && g.classId === props.bestClassId;
            const color = () =>
              isMatch()
                ? "var(--emerald)"
                : g.distance < props.oodThreshold
                  ? "var(--cyan)"
                  : "var(--rose)";
            return (
              <div class="gauge-row">
                <span class="mono" style={{ color: isMatch() ? "var(--emerald)" : "var(--text)" }}>
                  {g.label}
                </span>
                <div class="gauge-track">
                  <div
                    class="gauge-fill"
                    style={{ width: `${pct()}%`, background: color() }}
                  />
                  <div
                    class="ood-line"
                    style={{ left: `${oodPercent()}%` }}
                    title={`5σ OOD Gate (${props.oodThreshold.toFixed(3)})`}
                  />
                </div>
                <span class="mono" style={{ "text-align": "right", color: color() }}>
                  {g.distance.toFixed(3)}
                </span>
              </div>
            );
          }}
        </For>
      </Show>
    </div>
  );
}
