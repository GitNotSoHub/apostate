#!/usr/bin/env node
'use strict';

// Node launcher for the apostate-llm Python CLI.
//
// Resolution order:
//   1. APOSTATE_PYTHON=<python>  -> always run `python -c` with the workspace apostate.cli:main
//   2. `apostate` on PATH        -> exec the installed console script
//   3. importable `apostate`     -> run through the detected python
//   4. APOSTATE_SKIP_INSTALL=1   -> never auto-install, print instructions
//   5. otherwise install via pipx -> uv -> `pip install --user`, then retry

const { spawnSync } = require('child_process');

const RUNNER = 'import sys\nfrom apostate.cli import main\nsys.exit(main())';
const IS_WINDOWS = process.platform === 'win32';

function log(message) {
  process.stderr.write('[apostate-llm] ' + message + '\n');
}

function quote(arg) {
  return '"' + String(arg).replace(/(["\\])/g, '\\$1') + '"';
}

function shellSpawn(command, args, stdio) {
  if (IS_WINDOWS) {
    const line = [command].concat(args).map(quote).join(' ');
    return spawnSync(line, { stdio: stdio || 'inherit', shell: true, windowsHide: true });
  }
  return spawnSync(command, args, { stdio: stdio || 'inherit', windowsHide: true });
}

function plainSpawn(command, args, stdio) {
  return spawnSync(command, args, {
    stdio: stdio || 'inherit',
    windowsHide: true,
  });
}

function exitWith(result) {
  if (result.error) {
    log('failed to run: ' + result.error.message);
    process.exit(1);
  }
  process.exit(result.status === null ? 1 : result.status);
}

function commandWorks(command, args) {
  const result = plainSpawn(command, args, 'ignore');
  return result.error === undefined && result.status === 0;
}

function detectPython() {
  const candidates = [];
  if (process.env.APOSTATE_PYTHON) candidates.push(process.env.APOSTATE_PYTHON);
  candidates.push('python3', 'python');
  for (const candidate of candidates) {
    const result = plainSpawn(candidate, ['-c', 'import sys'], 'ignore');
    if (result.error === undefined && result.status === 0) {
      return candidate;
    }
  }
  return null;
}

function apostateOnPath() {
  const probe = shellSpawn('apostate', ['--version'], 'ignore');
  return probe.error === undefined && probe.status === 0;
}

function moduleImportable(python) {
  if (!python) return false;
  return commandWorks(python, ['-c', 'import apostate']);
}

function runConsoleScript(args) {
  exitWith(shellSpawn('apostate', args));
}

function runThroughPython(python, args) {
  exitWith(plainSpawn(python, ['-c', RUNNER].concat(args)));
}

function tryInstall(python) {
  const attempts = [];
  attempts.push(['pipx', ['install', 'apostate-llm']]);
  attempts.push(['uv', ['tool', 'install', 'apostate-llm']]);
  if (python) {
    attempts.push([python, ['-m', 'pip', 'install', '--user', 'apostate-llm']]);
  }
  for (const [command, args] of attempts) {
    log('installing apostate-llm via ' + command);
    const result = plainSpawn(command, args, 'inherit');
    if (result.error === undefined && result.status === 0) {
      return true;
    }
  }
  return false;
}

function printInstructions() {
  log('apostate-llm (Python) is not installed and auto-install is disabled.');
  log('install it with one of:');
  log('  pipx install apostate-llm');
  log('  uv tool install apostate-llm');
  log('  python -m pip install --user apostate-llm');
  log('then run: apostate --help');
  process.exit(1);
}

function main() {
  const args = process.argv.slice(2);
  const forcedPython = process.env.APOSTATE_PYTHON;
  const skipInstall = process.env.APOSTATE_SKIP_INSTALL === '1';

  if (forcedPython) {
    runThroughPython(forcedPython, args);
  }

  if (apostateOnPath()) {
    runConsoleScript(args);
  }

  const python = detectPython();
  if (moduleImportable(python)) {
    runThroughPython(python, args);
  }

  if (skipInstall) {
    printInstructions();
  }

  if (python && tryInstall(python)) {
    if (apostateOnPath()) {
      runConsoleScript(args);
    }
    if (moduleImportable(python)) {
      runThroughPython(python, args);
    }
  }

  printInstructions();
}

main();
