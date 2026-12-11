import { existsSync } from 'node:fs';
import path from 'node:path';

/** Use the optional CPU wheels only in the algorithm service process. */
export function cpuAlgorithmEnv(python) {
  const env = { CUDA_VISIBLE_DEVICES: '-1' };
  const packages = path.resolve(path.dirname(python), '..', 'aic-cpu-inference');
  if (!existsSync(path.join(packages, 'torch', 'version.py'))) return env;

  return {
    ...env,
    PYTHONPATH: [packages, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter),
    OMP_NUM_THREADS: process.env.OMP_NUM_THREADS || '1',
    MKL_NUM_THREADS: process.env.MKL_NUM_THREADS || '1',
  };
}
