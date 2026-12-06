// Browser checks of the panel's keyboard and preview rules. SIMULATOR ONLY.
//
//   .venv/bin/python -m xarm5.server --sim --no-browser --port 8782
//
// then open http://127.0.0.1:8782/ in a Playwright-driven browser and run this
// function with the page. It refuses any page that is not the simulator on that
// port. Returns what happened; `pass` says whether each rule held.
async (page) => {
  const PORT = '8782';
  if (!page.url().startsWith(`http://127.0.0.1:${PORT}/`)) throw new Error('wrong page: ' + page.url());
  const state = async () => page.evaluate(async () => (await (await fetch('/api/state')).json()).state);
  const until = async (pred, ms = 15000) => {
    const t0 = Date.now();
    for (;;) {
      const s = await state();
      if (pred(s)) return s;
      if (Date.now() - t0 > ms) throw new Error('timeout: ' + JSON.stringify({ r: s.ready, m: s.moving, t: s.state_text, j: s.joints }));
      await page.waitForTimeout(60);
    }
  };
  const first = await state();
  if (!first.simulated) throw new Error('not the simulator');
  const out = { pass: {} };
  const posts = [];
  page.on('request', (r) => { if (r.method() === 'POST') posts.push(new URL(r.url()).pathname); });

  // Start clean: stopped, enabled, at home.
  await page.evaluate(() => fetch('/api/stop', { method: 'POST' }));
  await page.evaluate(() => fetch('/api/enable', { method: 'POST' }));
  await until((s) => s.ready && !s.moving);
  await page.evaluate(() => fetch('/api/speed', { method: 'POST', body: JSON.stringify({ joint: 60 }) }));
  await page.evaluate(() => fetch('/api/home', { method: 'POST' }));
  await page.waitForTimeout(200);
  await until((s) => s.ready && !s.moving && Math.abs(s.joints[0]) < 0.05);
  await page.waitForTimeout(200);

  // 1. Enter after clicking a jog key must not jog again.
  const plus = page.getByRole('button', { name: 'Jog J1 positive' });
  await plus.click();
  await page.waitForTimeout(200);
  await until((s) => !s.moving);
  const afterClick = (await state()).joints[0];
  await page.keyboard.press('Enter');
  await page.waitForTimeout(300);
  await until((s) => !s.moving);
  const afterEnter = (await state()).joints[0];
  out.enterAfterClick = { afterClick: +afterClick.toFixed(2), afterEnter: +afterEnter.toFixed(2) };
  out.pass.enterDoesNotRejog = Math.abs(afterEnter - afterClick) < 0.01;

  // 2. Holding Enter on a key focused on purpose (Tab) fires it once, not repeatedly.
  await plus.focus();
  const before = posts.filter((p) => p === '/api/jog_joint').length;
  await page.keyboard.down('Enter');
  for (let i = 0; i < 8; i++) { await page.keyboard.down('Enter'); await page.waitForTimeout(30); }  // auto-repeat
  await page.keyboard.up('Enter');
  await page.waitForTimeout(300);
  await until((s) => !s.moving);
  out.heldEnterJogs = posts.filter((p) => p === '/api/jog_joint').length - before;
  out.pass.heldEnterFiresOnce = out.heldEnterJogs === 1;
  await page.evaluate(() => document.activeElement && document.activeElement.blur());

  // 3. Space with a jog key focused is STOP, not a jog.
  await plus.focus();
  const jogsBefore = posts.filter((p) => p === '/api/jog_joint').length;
  const stopsBefore = posts.filter((p) => p === '/api/stop').length;
  await page.keyboard.press('Space');
  await page.waitForTimeout(300);
  out.pass.spaceIsStopNotJog = posts.filter((p) => p === '/api/jog_joint').length === jogsBefore
    && posts.filter((p) => p === '/api/stop').length === stopsBefore + 1;
  await page.evaluate(() => document.activeElement && document.activeElement.blur());
  await page.evaluate(() => fetch('/api/enable', { method: 'POST' }));
  await until((s) => s.ready && !s.moving);

  // 4. While the arm moves, a target cannot be typed in (it would start from a mid-move pose).
  await page.evaluate(() => fetch('/api/speed', { method: 'POST', body: JSON.stringify({ joint: 20 }) }));
  await page.evaluate(() => fetch('/api/move_joints', { method: 'POST', body: JSON.stringify({ angles: [120, 0, 0, 0, 0], speed: 60 }) }));
  await page.waitForTimeout(200);
  await until((s) => !s.moving && Math.abs(s.joints[0] - 120) < 0.1, 20000);
  await page.waitForTimeout(250);
  await page.locator('#btn-home').click();          // a long move home at 20 deg/s
  await until((s) => s.moving, 4000);
  await page.waitForTimeout(700);
  const field3 = page.locator('.joint__value').nth(2);
  const slider3 = page.locator('.joint input[type="range"]').nth(2);
  out.whileMoving = { fieldDisabled: await field3.isDisabled(), sliderDisabled: await slider3.isDisabled() };
  if (!out.whileMoving.fieldDisabled) {
    await field3.fill('-30');
    await field3.dispatchEvent('change');
    await page.waitForTimeout(250);
    out.whileMoving.hint = await page.locator('#joints-hint').textContent();
    out.whileMoving.j1Field = await page.locator('.joint__value').nth(0).inputValue();
  }
  await page.evaluate(() => fetch('/api/stop', { method: 'POST' }));
  await page.waitForTimeout(300);
  await page.evaluate(() => fetch('/api/enable', { method: 'POST' }));
  await until((s) => s.ready && !s.moving);
  await page.waitForTimeout(300);
  out.afterMove = { moveArmed: await page.locator('#btn-move').isEnabled() };
  out.pass.noTargetWhileMoving = out.whileMoving.fieldDisabled && out.whileMoving.sliderDisabled && !out.afterMove.moveArmed;

  // 5. The normal path still works: preview, Move to target, truthful hint, arrival clears it.
  await page.evaluate(() => fetch('/api/speed', { method: 'POST', body: JSON.stringify({ joint: 60 }) }));
  const j1 = (await state()).joints[0];
  const field1 = page.locator('.joint__value').nth(0);
  await field1.fill(String(Math.round(j1) - 25));
  await field1.dispatchEvent('change');
  await page.waitForTimeout(200);
  const hintStill = await page.locator('#joints-hint').textContent();
  await page.locator('#btn-move').click();
  await until((s) => s.moving, 4000);
  await page.waitForTimeout(150);
  const hintMoving = await page.locator('#joints-hint').textContent();
  await until((s) => !s.moving && Math.abs(s.joints[0] - (Math.round(j1) - 25)) < 0.1, 20000);
  await page.waitForTimeout(300);
  out.normalMove = { hintStill, hintMoving, hintAfter: await page.locator('#joints-hint').textContent() };
  out.pass.normalMoveWorks = /preview/i.test(hintStill) && /moving/i.test(hintMoving) && out.normalMove.hintAfter === '';

  // 6. A pointer click leaves no key focused, so a later Enter cannot press it again.
  //    The gripper keys show it best: nothing disables them after a click.
  if (await page.locator('#btn-grip-enable').isEnabled()) await page.locator('#btn-grip-enable').click();
  await until((s) => s.gripper.enabled, 6000);
  await page.waitForTimeout(200);
  const gripBefore = posts.filter((p) => p === '/api/gripper').length;
  await page.locator('#btn-grip-close').click();
  await until((s) => s.gripper.position === 'closed' && !s.gripper.moving, 8000);
  await page.waitForTimeout(200);
  out.focusAfterClick = await page.evaluate(() => document.activeElement.id || document.activeElement.tagName);
  await page.keyboard.press('Enter');
  await page.waitForTimeout(400);
  out.gripperPostsForOneClick = posts.filter((p) => p === '/api/gripper').length - gripBefore;
  out.pass.clickLeavesNoKeyFocused = out.focusAfterClick === 'BODY';
  out.pass.enterDoesNotRepeatGripper = out.gripperPostsForOneClick === 1;

  out.allPass = Object.values(out.pass).every(Boolean);
  return out;
}
