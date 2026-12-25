// The device worker for the end-to-end test: a machine without a restore image.
import { STATE, reportError, setState, startThread } from '../../runtime.js';

let thread = null;
self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'start') thread = await startThread(data);
    else if (data.type === 'machine') self.postMessage({ type: 'ram', base: thread.exports.test_machine(data.framebuffer) >>> 0 });
    else if (data.type === 'run') { thread.exports.test_run(data.entry); setState(thread, STATE.STOPPED); }
  } catch (error) { reportError(thread, error); }
};
