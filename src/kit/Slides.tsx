import type { ReactNode } from "react";
import { Button } from "@aether/ui";

export type Slide<F = string> = { title: string; focus?: F; body: ReactNode[] };

/** A lesson you step through: one idea per slide, then the workspace. */
export function Slides<F>({ slides, index, onIndex, onDone, doneLabel = "Start the challenge", layout = "card" }: {
  slides: Slide<F>[]; index: number; onIndex: (i: number) => void; onDone: () => void; doneLabel?: string; layout?: "card" | "bar";
}) {
  const slide = slides[index];
  if (layout === "bar") {
    return (
      <section className="demo-banner" aria-label={`Lesson step ${index + 1} of ${slides.length}`}>
        <div className="demo-banner-copy" key={index}>
          <div className="demo-banner-head">
            <span className="lab-step">Step {index + 1} of {slides.length}</span>
            <h2>{slide.title}</h2>
          </div>
          <p>{slide.body.map((t, i) => <span key={i}>{i > 0 ? " " : ""}{t}</span>)}</p>
        </div>
        <div className="demo-banner-nav">
          <Button disabled={index === 0} onClick={() => onIndex(index - 1)}>Back</Button>
          <span className="lab-dots" aria-hidden="true">{slides.map((s, i) => <i key={s.title} data-on={i === index} />)}</span>
          {index < slides.length - 1
            ? <Button primary onClick={() => onIndex(index + 1)}>Next</Button>
            : <Button primary onClick={onDone}>{doneLabel}</Button>}
        </div>
      </section>
    );
  }
  return <>
    <span className="lab-step">Step {index + 1} of {slides.length}</span>
    <div className="lab-slide" key={index}>
      <h2>{slide.title}</h2>
      {slide.body.map((t, i) => <p key={i}>{t}</p>)}
    </div>
    <div className="lab-steps">
      <Button disabled={index === 0} onClick={() => onIndex(index - 1)}>Back</Button>
      <span className="lab-dots" aria-hidden="true">{slides.map((s, i) => <i key={s.title} data-on={i === index} />)}</span>
      {index < slides.length - 1
        ? <Button primary onClick={() => onIndex(index + 1)}>Next</Button>
        : <Button primary onClick={onDone}>{doneLabel}</Button>}
    </div>
  </>;
}
