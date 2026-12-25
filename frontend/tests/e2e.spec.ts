import { expect, test } from '@playwright/test'
import path from 'node:path'

const samples = path.resolve(process.cwd(), 'public/samples')

async function acceptNextDialog(page: import('@playwright/test').Page) {
  page.once('dialog', (dialog) => void dialog.accept())
}

async function switchLanguage(page: import('@playwright/test').Page, language: 'zh-CN' | 'en') {
  await page.locator('.settings-button').click()
  await page.locator('.settings-dialog select').selectOption(language)
  await expect(page.locator('html')).toHaveAttribute('lang', language)
  await page.locator('.settings-dialog footer button').click()
}

test('English 切换保留模型名、数据和推理结果，刷新后记住语言', async ({ page }) => {
  await page.goto('/')
  await expect(page.locator('.canvas-status.ok')).toBeVisible({ timeout: 15_000 })
  await page.locator('.model-name-field input').fill('我的模型')
  await page.getByRole('button', { name: /加载示例数据/ }).click()
  await expect(page.locator('.source-line')).toContainText('iris.csv')
  await page.locator('.compute-selector select').selectOption('cpu')
  await page.locator('.run-button').click()
  await expect(page.locator('.run-result.success')).toBeVisible({ timeout: 30_000 })
  await switchLanguage(page, 'en')
  await expect(page.locator('.model-name-field input')).toHaveValue('我的模型')
  await expect(page.locator('.run-button')).toContainText('Run')
  await expect(page.locator('.run-result.success')).toContainText('Run complete')
  await expect(page.locator('.current-data-item')).toContainText('iris.csv')
  await page.locator('.module-node').nth(1).click()
  await page.locator('.inspector input').first().fill('5')
  await expect(page.locator('.diagnostic-list')).toContainText('Linear expects 5 features')
  await page.reload()
  await expect(page.locator('.settings-button')).toHaveAccessibleName('Settings')
  await page.getByRole('searchbox').fill('dense')
  await expect(page.locator('.palette-item')).toHaveCount(1)
  await expect(page.locator('.palette-item')).toContainText('Linear')
  await switchLanguage(page, 'zh-CN')
  await expect(page.locator('.run-button')).toContainText('运行')
})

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
  await expect(page.locator('.compute-selector select')).toHaveValue('auto')
  await page.locator('.run-button').click()
  await expect(page.locator('.run-result.success')).toBeVisible({ timeout: 30_000 })
  const actual = await page.locator('.device-badge').innerText()
  await expect(page.locator('.compute-selector option:checked')).toContainText(actual.toLowerCase(), { timeout: 15_000 })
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
  await page.locator('.compute-selector select').selectOption('cpu')
  await page.locator('input[accept=".csv,.npy"]').setInputFiles(path.join(samples, 'iris.csv'))
  await expect(page.locator('.current-data-item')).toContainText('iris.csv')

  await page.locator('.visualize-toggle-row input').check()
  let streams = 0
  page.on('request', (request) => {
    if (request.url().endsWith('/api/visualize/stream')) streams++
  })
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
  await expect(page.locator('.viz-start-grid')).toContainText('CPU')
  await page.screenshot({ path: 'test-results/visualization-ui.png', fullPage: true })
  await switchLanguage(page, 'en')
  await expect(page.locator('.visualization-status.completed')).toContainText('Training complete')
  await expect(page.locator('.viz-progress-top')).toContainText('6 / 6')
  await expect(page.locator('.gradient-card img').first()).toBeVisible()
  expect(streams).toBe(1)
})

test('检测结果跨标签共享，延迟响应保留手选 CPU', async ({ page }) => {
  let requests = 0
  let release!: () => void
  const pending = new Promise<void>((resolve) => { release = resolve })
  await page.route('**/api/compute', async (route) => {
    requests++
    await pending
    await route.fulfill({ json: {
      default: 'auto', autoDevice: 'cuda:1', devices: [
        { id: 'cpu', label: 'CPU', available: true, detail: 'PyTorch CPU' },
        { id: 'cuda:0', label: 'CUDA 0', available: false, detail: '自检失败' },
        { id: 'cuda:1', label: 'CUDA 1 · 测试显卡', available: true, detail: '8 GiB 显存' },
      ],
    } })
  })
  await page.goto('/')
  const active = page.locator('.tab-panel.active')
  await active.locator('.compute-selector select').selectOption('cpu')
  release()
  await expect(active.locator('.compute-detail')).toHaveText('PyTorch CPU')
  await expect(active.locator('.compute-selector select')).toHaveValue('cpu')
  await page.getByRole('button', { name: '+ 新建模型' }).click()
  await expect(active.locator('.compute-selector select')).toHaveValue('auto')
  await expect(active.locator('.compute-detail')).toContainText('测试显卡')
  await expect(active.locator('option[value="cuda:0"]')).toHaveJSProperty('disabled', true)
  expect(requests).toBe(1)
})

test('Transformer Encoder 示例、Loss/Optimizer 配置与实时训练', async ({ page }) => {
  const duplicateKeys: string[] = []
  page.on('console', (message) => {
    if (message.text().includes('same key')) duplicateKeys.push(message.text())
  })
  page.on('dialog', (dialog) => void dialog.accept())
  await page.goto('/')
  await page.locator('.template-select').selectOption('sequence-encoder')
  await expect(page.locator('.module-node')).toHaveCount(10)
  await expect(page.locator('.canvas-status.ok')).toContainText('计算图合法', { timeout: 15_000 })
  await expect(page.locator('.palette-item').filter({ hasText: 'Encoder' })).toBeVisible()

  await page.locator('input[accept=".csv,.npy"]').setInputFiles(path.join(samples, 'sequence_signals.csv'))
  await expect(page.locator('.current-data-item')).toContainText('[120, 8, 4]')
  await page.getByRole('button', { name: '数据', exact: true }).click()
  await expect(page.locator('.data-workspace')).toContainText('pattern')
  await page.getByRole('button', { name: '模型', exact: true }).click()

  await page.locator('.run-button').click()
  await expect(page.locator('.run-result.success')).toBeVisible({ timeout: 30_000 })
  await expect(page.locator('.run-result.success')).toContainText('[120, 8, 4]')
  await expect(page.locator('.run-result.success')).toContainText('[120, 2]')

  await page.locator('.visualize-toggle-row input').check()
  await page.locator('.visualization-options input').fill('4')
  await page.getByRole('button', { name: /训练并可视化/ }).click()
  await expect(page.locator('.visualization-status.completed')).toContainText('训练完成', { timeout: 60_000 })
  await expect(page.locator('.viz-start-grid')).toContainText('CrossEntropyLoss')
  await expect(page.locator('.viz-start-grid')).toContainText('AdamW')
  expect(await page.locator('.gradient-card').count()).toBeGreaterThanOrEqual(8)
  await page.screenshot({ path: 'test-results/transformer-visualization.png', fullPage: true })
  expect(duplicateKeys).toEqual([])
})

test('封装模型并一键在新标签页复用', async ({ page }) => {
  page.on('dialog', (dialog) => void dialog.accept())
  await page.goto('/')
  await page.locator('.template-select').selectOption('attention-package')
  await expect(page.locator('.canvas-status.ok')).toContainText('计算图合法', { timeout: 15_000 })
  await expect(page.locator('.module-node').filter({ hasText: 'Attention' })).toBeVisible()
  const name = `封装模型 ${Date.now()}`
  await page.locator('.workspace-toolbar').getByRole('button', { name: '封装模型' }).click()
  await page.locator('.modal-card input').first().fill(name)
  await page.locator('.modal-card textarea').fill('E2E 可复用模型')
  await page.locator('.modal-card').getByRole('button', { name: '封装模型' }).click()
  await expect(page.locator('.toast.success').filter({ hasText: '已封装' })).toBeVisible()

  const customItem = page.locator('.custom-model-item').filter({ hasText: name })
  await expect(customItem).toBeVisible({ timeout: 15_000 })
  await customItem.click()
  await expect(page.locator('.workspace-tab')).toHaveCount(2)
  await expect(page.locator('.tab-panel.active .model-name-field input')).toHaveValue(name)
  await expect(page.locator('.tab-panel.active .module-node')).toHaveCount(9)
})

test('左侧库拖拽：模块排序、数据跨目录移动、库顺序与持久化', async ({ page }) => {
  await page.goto('/')
  await expect(page.locator('.canvas-status.ok')).toContainText('计算图合法', { timeout: 15_000 })

  const basicFolder = page.locator('.tree-folder').filter({ hasText: '基础' }).first()
  const basicItems = basicFolder.locator('.palette-item')
  await expect(basicItems.first()).toContainText('Input')
  await basicItems.filter({ hasText: 'Linear' }).dragTo(basicItems.filter({ hasText: 'Input' }))
  await expect(basicItems.first()).toContainText('Linear')
  await page.waitForTimeout(500)

  // 将 Iris 移到合成回归示例之前。
  const irisItem = page.locator('.data-library-item').filter({ hasText: 'Iris 鸢尾花' })
  const regressionItem = page.locator('.data-library-item').filter({ hasText: '合成回归' })
  await irisItem.scrollIntoViewIfNeeded()
  await regressionItem.scrollIntoViewIfNeeded()
  await irisItem.dragTo(regressionItem)
  await page.waitForTimeout(500)
  const regressionFolder = page.locator('.tree-folder').filter({ hasText: '回归任务' }).first()
  await expect(regressionFolder).toContainText('Iris 鸢尾花')
  await expect(regressionFolder).toContainText('合成回归')

  // Drag the whole module library below the data library.
  const moduleGrip = page.locator('.library-root').filter({ hasText: '模块库' }).locator('.library-drag-grip')
  const dataRoot = page.locator('.library-root').filter({ hasText: '数据库' })
  await moduleGrip.dragTo(dataRoot)
  await page.waitForTimeout(300)
  const positions = await page.locator('.library-root').evaluateAll((elements) =>
    elements.map((element) => ({
      name: element.querySelector('strong')?.textContent ?? '',
      top: element.getBoundingClientRect().top,
    })),
  )
  const dataPosition = positions.find((item) => item.name === '数据库')?.top ?? 0
  const modulePosition = positions.find((item) => item.name === '模块库')?.top ?? 0
  expect(dataPosition).toBeLessThan(modulePosition)

  // Layout is persisted in localStorage and restored after reload.
  await page.reload()
  await page.locator('.canvas-status.ok').waitFor({ timeout: 15_000 })
  const restoredBasic = page.locator('.tree-folder').filter({ hasText: '基础' }).first().locator('.palette-item')
  await expect(restoredBasic.first()).toContainText('Linear')
  const restoredPositions = await page.locator('.library-root').evaluateAll((elements) =>
    elements.map((element) => ({
      name: element.querySelector('strong')?.textContent ?? '',
      top: element.getBoundingClientRect().top,
    })),
  )
  expect((restoredPositions.find((item) => item.name === '数据库')?.top ?? 0)).toBeLessThan(
    (restoredPositions.find((item) => item.name === '模块库')?.top ?? 0),
  )
})

test('Nano-GPT：位置编码、因果 Attention、next-token 推理与训练可视化', async ({ page }) => {
  page.on('dialog', (dialog) => void dialog.accept())
  await page.goto('/')
  await page.locator('.template-select').selectOption('nanogpt')
  await expect(page.locator('.module-node')).toHaveCount(20)
  await expect(page.locator('.canvas-status.ok')).toContainText('计算图合法', { timeout: 15_000 })
  await expect(page.locator('.module-node').filter({ hasText: 'PosEncoding' })).toBeVisible()
  await expect(page.locator('.module-node').filter({ hasText: 'Causal Attention' }).first()).toBeVisible()

  await page.locator('input[accept=".csv,.npy"]').setInputFiles(path.join(samples, 'nanogpt_tokens.csv'))
  await expect(page.locator('.current-data-item')).toContainText('[32, 8, 16]')
  await page.locator('.run-button').click()
  await expect(page.locator('.run-result.success')).toBeVisible({ timeout: 30_000 })
  await expect(page.locator('.run-result.success')).toContainText('[32, 8, 16]')
  await expect(page.locator('.run-result.success')).toContainText('下一 Token 预测（16 词表）')

  await page.locator('.visualize-toggle-row input').check()
  await page.locator('.visualization-options input').fill('3')
  await page.getByRole('button', { name: /训练并可视化/ }).click()
  await expect(page.locator('.visualization-status.completed')).toContainText('训练完成', { timeout: 60_000 })
  await expect(page.locator('.viz-start-grid')).toContainText('CrossEntropyLoss (next token)')
  await expect(page.locator('.viz-start-grid')).toContainText('AdamW')
  await expect(page.locator('.viz-metric-card.score')).toContainText('Token Accuracy')
  expect(await page.locator('.gradient-card').count()).toBeGreaterThanOrEqual(8)
  await page.screenshot({ path: 'test-results/nanogpt-ui.png', fullPage: true })
})

test('工具窗口、资源搜索与画布拖放', async ({ page }) => {
  await page.goto('/')
  await expect(page.locator('.canvas-status.ok')).toBeVisible({ timeout: 15_000 })
  await page.keyboard.press('Alt+1')
  await expect(page.locator('.unified-sidebar')).toBeHidden()
  await page.keyboard.press('Control+k')
  const search = page.getByRole('searchbox', { name: '查找资源' })
  await expect(search).toBeFocused()
  await search.fill('全连接')
  const module = page.locator('.palette-item')
  await expect(module).toHaveCount(1)
  await expect(module).toContainText('Linear')
  await module.dragTo(page.locator('.react-flow__pane'), { targetPosition: { x: 185, y: 90 } })
  await expect(page.locator('.module-node')).toHaveCount(6)
  await expect(page.locator('.inspector')).toContainText('Linear 参数')
  await expect(page.locator('.diagnostic-list')).toBeVisible()
  await page.getByRole('button', { name: '删除这个节点' }).click()
  await expect(page.locator('.canvas-status.ok')).toBeVisible()
  await page.keyboard.press('Alt+4')
  await expect(page.locator('.run-panel-body')).toBeHidden()
  await page.keyboard.press('Alt+4')
  await expect(page.locator('.run-panel-body')).toBeVisible()
  await page.getByRole('button', { name: /加载示例数据/ }).click()
  await expect(page.locator('.source-line')).toContainText('iris.csv')
  await page.keyboard.press('Control+s')
  await expect(page.getByRole('dialog')).toBeVisible()
})
