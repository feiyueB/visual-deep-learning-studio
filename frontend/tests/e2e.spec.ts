import { expect, test } from '@playwright/test'

test('完整图形化流程：校验、真实运行、添加/删除、保存/加载、导出', async ({ page }) => {
  const browserErrors: string[] = []
  page.on('pageerror', (error) => browserErrors.push(error.message))

  await page.goto('/')
  await expect(page.getByText('Visual Deep Learning Studio').first()).toBeVisible()
  await expect(page.locator('.module-node')).toHaveCount(5)

  // 后端形状推断必须完成，并显示真实参数量。
  await expect(page.locator('.canvas-status.ok')).toContainText('计算图合法', { timeout: 15_000 })
  await expect(page.locator('.node-status-dot.ok')).toHaveCount(5)

  // 点击 Run，等待独立进程执行 PyTorch 并返回摘要。
  await page.getByRole('button', { name: 'Run' }).click()
  await expect(page.locator('.run-result.success')).toBeVisible({ timeout: 30_000 })
  await expect(page.locator('.run-result.success')).toContainText('[1, 10]')
  await expect(page.locator('.run-result.success')).toContainText('101,770')
  await expect(page.locator('.run-result.success')).toContainText('输出摘要')

  // 从模块库添加到画布，触发校验错误，再删除恢复合法。
  await page.getByRole('button', { name: /ReLU/ }).last().click()
  await expect(page.locator('.module-node')).toHaveCount(6)
  await expect(page.locator('.canvas-status.bad')).toContainText('需要修复', { timeout: 15_000 })
  await page.keyboard.press('Delete')
  await expect(page.locator('.module-node')).toHaveCount(5)
  await expect(page.locator('.canvas-status.ok')).toContainText('计算图合法', { timeout: 15_000 })

  // 保存模型并从服务端列表重新打开。
  const modelName = `E2E 浏览器保存 ${Date.now()}`
  await page.getByRole('button', { name: '保存' }).click()
  const nameInput = page.locator('.modal-card input').first()
  await nameInput.fill(modelName)
  await page.getByRole('button', { name: '保存模型' }).click()
  await expect(page.locator('.toast.success').filter({ hasText: '已保存到服务端' })).toBeVisible()

  await page.getByRole('button', { name: '打开' }).click()
  await expect(page.locator('.model-list-item').filter({ hasText: modelName })).toBeVisible({ timeout: 15_000 })
  await page.locator('.model-list-item').filter({ hasText: modelName }).getByRole('button', { name: '打开' }).click()
  await expect(page.locator('.toast.success').filter({ hasText: '已打开模型' })).toBeVisible()
  await expect(page.locator('.model-name-field input')).toHaveValue(modelName)

  // 导出代码并展示真实生成的 PyTorch 源码。
  await page.getByRole('button', { name: '导出代码' }).click()
  await expect(page.locator('.code-view')).toContainText('import torch')
  await expect(page.locator('.code-view')).toContainText('nn.Linear(784, 128)')
  await expect(page.locator('.code-view')).toContainText('return v4')
  await page.screenshot({ path: 'test-results/final-ui.png', fullPage: true })

  expect(browserErrors).toEqual([])
})
