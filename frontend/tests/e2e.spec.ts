import { expect, test } from '@playwright/test'
import path from 'node:path'

const samples = path.resolve(process.cwd(), 'public/samples')

test('完整图形化流程：真实 Iris 数据、运行、添加/删除、保存/加载、导出', async ({ page }) => {
  const browserErrors: string[] = []
  page.on('pageerror', (error) => browserErrors.push(error.message))

  await page.goto('/')
  await expect(page.getByText('Visual Deep Learning Studio').first()).toBeVisible()
  await expect(page.locator('.module-node')).toHaveCount(5)
  await expect(page.locator('.canvas-status.ok')).toContainText('计算图合法', { timeout: 15_000 })
  await expect(page.locator('.node-status-dot.ok')).toHaveCount(5)

  // 数据与模型分离：通过数据面板选择真实 CSV。
  await page.locator('.data-panel input[type=file]').setInputFiles(path.join(samples, 'iris.csv'))
  await expect(page.locator('.dataset-card')).toContainText('iris.csv')
  await expect(page.locator('.dataset-card')).toContainText('[150, 4]')
  await expect(page.locator('.data-panel')).toContainText('导入数据')
  await expect(page.locator('.data-panel')).toContainText('species')

  // Run 必须真实使用导入数据，并返回 batch=150 的输出。
  await page.getByRole('button', { name: 'Run' }).click()
  await expect(page.locator('.run-result.success')).toBeVisible({ timeout: 30_000 })
  await expect(page.locator('.data-source-banner.imported')).toContainText('当前使用的是导入数据。')
  await expect(page.locator('.run-result.success')).toContainText('[150, 4]')
  await expect(page.locator('.run-result.success')).toContainText('[150, 3]')
  await expect(page.locator('.run-result.success')).toContainText('131')
  await expect(page.locator('.task-preview-card')).toContainText('分类预测预览')
  await expect(page.locator('.task-preview-card')).toContainText('真实')

  // 从模块库添加到画布，触发校验错误，再删除恢复合法。
  await page.getByRole('button', { name: /ReLU/ }).last().click()
  await expect(page.locator('.module-node')).toHaveCount(6)
  await expect(page.locator('.canvas-status.bad')).toContainText('需要修复', { timeout: 15_000 })
  await page.keyboard.press('Delete')
  await expect(page.locator('.module-node')).toHaveCount(5)
  await expect(page.locator('.canvas-status.ok')).toContainText('计算图合法', { timeout: 15_000 })

  // 保存模型并从服务端列表重新打开。数据与模型分开，不写入模型文件。
  const modelName = `E2E Iris ${Date.now()}`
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
  await expect(page.locator('.data-panel')).toContainText('随机示例')

  // 导出代码并展示真实生成的 PyTorch 源码。
  await page.getByRole('button', { name: '导出代码' }).click()
  await expect(page.locator('.code-view')).toContainText('import torch')
  await expect(page.locator('.code-view')).toContainText('nn.Linear(4, 16)')
  await expect(page.locator('.code-view')).toContainText('return v4')
  await page.screenshot({ path: 'test-results/final-ui.png', fullPage: true })

  expect(browserErrors).toEqual([])
})

test('Conv2D 图片数据：预览真实图像并执行导入数据 Run', async ({ page }) => {
  page.on('dialog', (dialog) => void dialog.accept())
  await page.goto('/')
  await page.locator('.template-select').selectOption('digits')
  await expect(page.locator('.module-node')).toHaveCount(8)
  await expect(page.locator('.canvas-status.ok')).toContainText('计算图合法', { timeout: 15_000 })
  await expect(page.locator('.data-panel')).toContainText('图像输入')

  await page.locator('.data-panel input[type=file]').setInputFiles(path.join(samples, 'digit_7.png'))
  await expect(page.locator('.dataset-card')).toContainText('digit_7.png')
  await expect(page.locator('.dataset-card')).toContainText('[1, 1, 8, 8]')
  await expect(page.locator('.image-preview-wrap img')).toBeVisible()

  await page.getByRole('button', { name: 'Run' }).click()
  await expect(page.locator('.run-result.success')).toBeVisible({ timeout: 30_000 })
  await expect(page.locator('.data-source-banner.imported')).toContainText('当前使用的是导入数据。')
  await expect(page.locator('.run-result.success')).toContainText('[1, 1, 8, 8]')
  await expect(page.locator('.run-result.success')).toContainText('[1, 10]')
  await expect(page.locator('.task-preview-card')).toContainText('分类预测预览')
})


test('Linear 回归示例：合成回归 CSV 导入、形状预览与真实回归输出', async ({ page }) => {
  page.on('dialog', (dialog) => void dialog.accept())
  await page.goto('/')
  await page.locator('.template-select').selectOption('regression')
  await expect(page.locator('.canvas-status.ok')).toContainText('计算图合法', { timeout: 15_000 })

  await page.locator('.data-panel input[type=file]').setInputFiles(path.join(samples, 'regression.csv'))
  await expect(page.locator('.dataset-card')).toContainText('regression.csv')
  await expect(page.locator('.dataset-card')).toContainText('[442, 10]')
  await expect(page.locator('.dataset-card')).toContainText('target')

  await page.getByRole('button', { name: 'Run' }).click()
  await expect(page.locator('.run-result.success')).toBeVisible({ timeout: 30_000 })
  await expect(page.locator('.data-source-banner.imported')).toContainText('当前使用的是导入数据。')
  await expect(page.locator('.run-result.success')).toContainText('[442, 10]')
  await expect(page.locator('.run-result.success')).toContainText('[442, 1]')
  await expect(page.locator('.task-preview-card')).toContainText('回归输出预览')
})
