import { useEffect, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import { LogoMark } from './Logo';

// What the server is most likely doing at each point of a cold start.
function stage(s) {
  if (s < 5) return 'Connecting to the analyst…';
  if (s < 20) return 'The server was asleep. Starting it up…';
  if (s < 60) return 'Loading the language and search models…';
  return 'Nearly there. The first start after a quiet spell can take a minute or two.';
}

const clock = (s) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;

// Full-screen wait shown while the backend wakes up. It stays invisible for
// the first moment so a warm server never causes a flash.
export default function WakeScreen({ failed, onRetry }) {
  const [visible, setVisible] = useState(false);
  const [seconds, setSeconds] = useState(0);

  useEffect(() => {
    const show = setTimeout(() => setVisible(true), 700);
    return () => clearTimeout(show);
  }, []);

  useEffect(() => {
    if (failed) return undefined;
    setSeconds(0);
    const t0 = Date.now();
    const tick = setInterval(() => setSeconds(Math.floor((Date.now() - t0) / 1000)), 1000);
    return () => clearInterval(tick);
  }, [failed]);

  if (!visible && !failed) return <div className="wake" aria-hidden="true" />;

  return (
    <main className="wake">
      <div className="wake-card" role="status" aria-live="polite">
        <div className={`wake-wheel${failed ? ' is-stopped' : ''}`}>
          <svg className="wake-ring" viewBox="0 0 120 120" aria-hidden="true">
            <circle className="wake-track" cx="60" cy="60" r="54" />
            <circle className="wake-arc" cx="60" cy="60" r="54" pathLength="100" />
          </svg>
          <span className="wake-mark"><LogoMark size={56} /></span>
        </div>

        {failed ? (
          <>
            <h1 className="wake-title display">The analyst didn’t wake up</h1>
            <p className="wake-text">The server hasn’t answered in four minutes. It may be restarting or out of memory.</p>
            <button className="btn btn-primary" type="button" onClick={onRetry}>
              <RotateCcw size={16} /> Try again
            </button>
          </>
        ) : (
          <>
            <h1 className="wake-title display">Waking the analyst</h1>
            <p className="wake-text">{stage(seconds)}</p>
            <p className="wake-clock" aria-hidden="true">{clock(seconds)}</p>
          </>
        )}
      </div>
    </main>
  );
}
