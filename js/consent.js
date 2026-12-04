// Asks before the AI models are downloaded. They run on the visitor's own device (photos are
// never uploaded), but they are tens of megabytes fetched from Hugging Face and jsDelivr, so
// nothing is downloaded until the visitor agrees.

const KEY = 'diorama-slicer.models'; // 'yes' | 'no', only stored when "Remember my choice" is ticked
let session = null;                  // this visit's answer when it isn't remembered
let open = null;                     // the question currently on screen, shared by callers

const stored = () => { try { return localStorage.getItem(KEY); } catch { return null; } };

/** True if the visitor has already agreed (this visit or remembered). */
export const modelsAllowed = () => (session ?? stored()) === 'yes';

/**
 * Ask whether the AI models may be downloaded.
 * @param {{force?: boolean}} o force: ask again even after "Not now" (for an explicit action
 *   such as pressing Re-estimate or choosing AI outline); otherwise an earlier answer stands.
 * @returns {Promise<boolean>}
 */
export function askModels({ force = false } = {}) {
  const prior = session ?? stored();
  if (prior === 'yes') return Promise.resolve(true);
  if (prior === 'no' && !force) return Promise.resolve(false);
  if (open) return open;
  const dlg = document.getElementById('modelDialog');
  open = new Promise((resolve) => {
    const done = (yes) => {
      const v = yes ? 'yes' : 'no';
      session = v;
      try {
        if (document.getElementById('modelRemember').checked) localStorage.setItem(KEY, v);
        else localStorage.removeItem(KEY);
      } catch { /* storage blocked: the answer lasts for this visit */ }
      dlg.close();
      open = null;
      resolve(yes);
    };
    document.getElementById('modelYes').onclick = () => done(true);
    document.getElementById('modelNo').onclick = () => done(false);
    dlg.oncancel = (e) => { e.preventDefault(); done(false); }; // Esc = Not now
    dlg.showModal();
    document.getElementById('modelYes').focus();
  });
  return open;
}
