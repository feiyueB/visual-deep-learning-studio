import { expect, test } from '@playwright/test'
import path from 'node:path'

const samples = path.resolve(process.cwd(), 'public/samples')

async function acceptNextDialog(page: import('@playwright/test').Page) {
  page.once('dialog', (dialog) => void dialog.accept())
}

test('标签页、统一资源库、数据视图和真实推理流程', async ({ page }) => {
  const browserErrors: string[] = []
  page.on('pageerror', (error) => browserErrors.push(error.message))

  await page.goto('/')
  await expect(page.getByText('Visual Deep Learning Studio').first()).toBeVisible()
  await expect(page.locator('.module-node')).toHaveCount(5)
  await expect(page.locator('.canvas-status.ok')).toContainText('计算图合法', { timeout: 15_000 })

  // 模块库和数据库在同一列，都有自己的可折叠子目录。
  await expect(page.locator('.library-root-header')).toHaveCount(2)
  await expect(page.locator('.library-root-header').first()).toContainText('模块库')
  await expect(page.locator('.library-root-header').nth(1)).toContainText('数据库')
  await page.locator('.tree-folder-header').filter({ hasText: '组合' }).click()
  await expect(page.getByRole('button', { name: /Add/ }).last()).toHaveCount(0)
  await page.locator('.tree-folder-header').filter({ hasText: '组合' }).click()

  // 通过数据库上传真实 CSV。
  await page.locator('input[accept=".csv,.npy"]').setInputFiles(path.join(samples, 'iris.csv'))
  await expect(page.locator('.current-data-item')).toContainText('iris.csv')
  await expect(page.locator('.current-data-item')).toContainText('[150, 4]')

  // 当前标签页的数据视图显示表格。
  await page.getByRole('button', { name: '数据', exact: true }).click()
  await expect(page.locator('.data-workspace')).toContainText('数据表格')
  await expect(page.locator('.data-workspace')).toContainText('species')
  await expect(page.locator('.data-preview-table.large tbody tr').first()).toBeVisible()
  await page.getByRole('button', { name: '模型', exact: true }).click()

  // 关闭可视化开关时执行普通真实推理。
  await page.locator('.run-button').click()
  await expect(page.locator('.run-result.success')).toBeVisible({ timeout: 30_000 })
  await expect(page.locator('.data-source-banner.imported')).toContainText('当前使用的是导入数据。')
  await expect(page.locator('.run-result.success')).toContainText('[150, 4]')
  await expect(page.locator('.run-result.success')).toContainText('[150, 3]')

  // 新标签页拥有独立模型状态。
  await page.getByRole('button', { name: '+ 新建模型' }).click()
  await expect(page.locator('.workspace-tab')).toHaveCount(2)
  const activePanel = page.locator('.tab-panel.active')
  await acceptNextDialog(page)
  await activePanel.locator('.template-select').selectOption('regression')
  await expect(activePanel.locator('.model-name-field input')).toHaveValue('合成回归（教学数据）')
  await expect(activePanel.locator('.canvas-status.ok')).toContainText('计算图合法', { timeout: 15_000 })
  await page.getByRole('tab', { name: /Iris 三分类/ }).click()
  await expect(activePanel.locator('.model-name-field input')).toHaveValue('Iris 三分类（真实数据）')
  await expect(activePanel.locator('.current-data-item')).toContainText('iris.csv')

  // 保存和重新打开当前模型。
  const modelName = `E2E Iris ${Date.now()}`
  await activePanel.getByRole('button', { name: '保存' }).click()
  await page.locator('.modal-card input').first().fill(modelName)
  await page.getByRole('button', { name: '保存模型' }).click()
  await expect(page.locator('.toast.success').filter({ hasText: '已保存到服务端' })).toBeVisible()
  await activePanel.getByRole('button', { name: '打开' }).click()
  await expect(page.locator('.model-list-item').filter({ hasText: modelName })).toBeVisible({ timeout: 15_000 })
  await page.locator('.model-list-item').filter({ hasText: modelName }).getByRole('button', { name: '打开' }).click()
  await expect(activePanel.locator('.model-name-field input')).toHaveValue(modelName)

  // 导出当前模型的 PyTorch 代码。
  await activePanel.getByRole('button', { name: '导出代码' }).click()
  await expect(page.locator('.code-view')).toContainText('import torch')
  await expect(page.locator('.code-view')).toContainText('nn.Linear(4, 16)')
  await page.screenshot({ path: 'test-results/final-ui.png', fullPage: true })

  expect(browserErrors).toEqual([])
})

test('Conv2D 图片数据视图与真实图片推理', async ({ page }) => {
  page.on('dialog', (dialog) => void dialog.accept())
  await page.goto('/')
  await page.locator('.template-select').selectOption('digits')
  await expect(page.locator('.canvas-status.ok')).toContainText('计算图合法', { timeout: 15_000 })

  await page.locator('input[accept*=".png"]').setInputFiles(path.join(samples, 'digit_7.png'))
  await expect(page.locator('.current-data-item')).toContainText('digit_7.png')
  await expect(page.locator('.current-data-item')).toContainText('[1, 1, 8, 8]')
  await page.getByRole('button', { name: '数据', exact: true }).click()
  await expect(page.locator('.large-image-frame img')).toBeVisible()
  await expect(page.locator('.data-workspace')).toContainText('图像输入')
  await page.getByRole('button', { name: '模型', exact: true }).click()

  await page.locator('.run-button').click()
  await expect(page.locator('.run-result.success')).toBeVisible({ timeout: 30_000 })
  await expect(page.locator('.data-source-banner.imported')).toContainText('当前使用的是导入数据。')
  await expect(page.locator('.run-result.success')).toContainText('[1, 1, 8, 8]')
  await expect(page.locator('.run-result.success')).toContainText('[1, 10]')
})

test('合成回归数据表格与真实回归输出', async ({ page }) => {
  page.on('dialog', (dialog) => void dialog.accept())
  await page.goto('/')
  await page.locator('.template-select').selectOption('regression')
  await expect(page.locator('.canvas-status.ok')).toContainText('计算图合法', { timeout: 15_000 })
  await page.locator('input[accept=".csv,.npy"]').setInputFiles(path.join(samples, 'regression.csv'))
  await expect(page.locator('.current-data-item')).toContainText('[442, 10]')

  await page.locator('.run-button').click()
  await expect(page.locator('.run-result.success')).toBeVisible({ timeout: 30_000 })
  await expect(page.locator('.run-result.success')).toContainText('[442, 10]')
  await expect(page.locator('.run-result.success')).toContainText('[442, 1]')
  await expect(page.locator('.task-preview-card')).toContainText('回归输出预览')
})

test('实时可视化：CPU 训练、Loss/Accuracy 曲线和梯度图像新标签页', async ({ page }) => {
  await page.goto('/')
  await expect(page.locator('.canvas-status.ok')).toContainText('计算图合法', { timeout: 15_000 })
  await expect(page.locator('.compute-selector select')).toHaveValue('cpu')
  await page.locator('input[accept=".csv,.npy"]').setInputFiles(path.join(samples, 'iris.csv'))
  await expect(page.locator('.current-data-item')).toContainText('iris.csv')

  await page.locator('.visualize-toggle-row input').check()
  await page.locator('.visualization-options input').fill('6')
  await page.getByRole('button', { name: /训练并可视化/ }).click()

  await expect(page.locator('.workspace-tab')).toHaveCount(2)
  await expect(page.locator('.visualization-workspace')).toBeVisible({ timeout: 15_000 })
  await expect(page.locator('.visualization-status.completed')).toContainText('训练完成', { timeout: 60_000 })
  await expect(page.locator('.metric-chart-card')).toHaveCount(2)
  await expect(page.locator('.metric-chart-card').first()).toContainText('Loss 随时间变化')
  await expect(page.locator('.metric-chart-card').nth(1)).toContainText('Accuracy 随时间变化')
  await expect(page.locator('.gradient-card')).toHaveCount(2)
  await expect(page.locator('.gradient-card img').first()).toBeVisible()
  await expect(page.locator('.viz-progress-top')).toContainText('6 / 6')
  await page.screenshot({ path: 'test-results/visualization-ui.png', fullPage: true })
})
