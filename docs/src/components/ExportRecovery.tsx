import React, { useEffect, useState } from 'react';
import styles from './ExportRecovery.module.css';

const frames: ReadonlyArray<{
  title: string;
  detail: string;
  deduplicatedDetail?: string;
  states: [string, string, string];
  writes: number;
}> = [
  {
    title: 'Commit the upstream result',
    detail: 'Classification has finished. PostgreSQL keeps its output while the export job waits to run.',
    states: ['Completed', 'Queued', 'Waiting'],
    writes: 0,
  },
  {
    title: 'Dispatch the export',
    detail: 'Worker A owns the active export attempt. Its lease gives it authority to report the result.',
    states: ['Completed', 'Worker A', 'Waiting'],
    writes: 0,
  },
  {
    title: 'Write to the destination',
    detail: 'The receiver commits the export. Worker A has yet to report success to the scheduler.',
    states: ['Completed', 'Worker A', 'Written'],
    writes: 1,
  },
  {
    title: 'Lose the worker',
    detail: 'Worker A exits. Its lease expires with retry budget available, so Marie queues the export again.',
    states: ['Completed', 'Retry', 'Written'],
    writes: 1,
  },
  {
    title: 'Retry the export',
    detail: 'Worker B runs the same export. The receiver appends a second copy.',
    deduplicatedDetail: 'Worker B sends the same operation key. The receiver returns the saved result for that key.',
    states: ['Completed', 'Worker B', 'Written'],
    writes: 2,
  },
  {
    title: 'Accept one completion',
    detail: 'The scheduler accepts worker B’s completion and fences the old attempt. The destination contains two writes.',
    deduplicatedDetail: 'The scheduler accepts worker B’s completion. Both attempts used one operation key, so the destination contains one write.',
    states: ['Completed', 'Completed', 'Written'],
    writes: 2,
  },
];

const lanes = ['Classify job', 'Export job', 'Receiver'];

export default function ExportRecovery(): React.ReactElement {
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [deduplicate, setDeduplicate] = useState(false);
  const frame = frames[step];
  const last = step === frames.length - 1;
  const detail = deduplicate ? frame.deduplicatedDetail ?? frame.detail : frame.detail;
  const writes = deduplicate ? Math.min(frame.writes, 1) : frame.writes;

  useEffect(() => {
    if (!playing) return;
    const timer = window.setTimeout(() => {
      const next = step + 1;
      setStep(next);
      if (next === frames.length - 1) setPlaying(false);
    }, 4200);
    return () => window.clearTimeout(timer);
  }, [playing, step]);

  function goTo(next: number): void {
    setPlaying(false);
    setStep(next);
  }

  function togglePlayback(): void {
    if (last) setStep(0);
    setPlaying(!playing);
  }

  return (
    <section className={styles.demo} aria-label="Export retry walkthrough">
      <div className={styles.heading}>
        <strong>Export recovery</strong>
        <span>Step {step + 1} of {frames.length}</span>
      </div>
      <div className={styles.progress} aria-hidden="true">
        {frames.map((item, i) => <i key={item.title} data-filled={i <= step} />)}
      </div>
      <label className={styles.option}>
        <input type="checkbox" checked={deduplicate} onChange={event => setDeduplicate(event.target.checked)} />
        Deduplicate receiver writes by operation key
      </label>
      <div className={styles.diagram}>
        <div className={styles.lanes}>
          {lanes.map((lane, i) => (
            <div
              key={lane}
              className={styles.node}
              data-state={frame.states[i]}
              data-transfer={(step === 1 && i === 1) || ((step === 2 || step === 4) && i === 2)}
            >
              <strong>{lane}</strong>
              <span key={frame.states[i]}>{frame.states[i]}</span>
            </div>
          ))}
        </div>
        <div className={styles.record}>
          <span>Committed receiver writes</span>
          <strong>{writes}</strong>
        </div>
      </div>
      <div className={styles.caption} aria-live="polite" aria-atomic="true">
        <strong>{frame.title}</strong>
        <p>{detail}</p>
      </div>
      <div className={styles.controls}>
        <button type="button" className={styles.play} onClick={togglePlayback}>
          <span aria-hidden="true">{playing ? 'Ⅱ' : last ? '↻' : '▸'}</span>
          {playing ? 'Pause' : last ? 'Replay' : 'Play'}
        </button>
        <button type="button" disabled={step === 0} onClick={() => goTo(step - 1)}>← Back</button>
        <button type="button" disabled={last} onClick={() => goTo(step + 1)}>Next →</button>
      </div>
    </section>
  );
}
