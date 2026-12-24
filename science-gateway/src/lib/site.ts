/**
 * Texts of the earlier PanODE-DPMM page.
 */
export const SITE = {
  slug: 'PanODE-DPMM',
  navTitle: 'PanODE-DPMM',
  title: 'PanODE-DPMM',
  kicker: 'Python package',
  lead:
    'Research code for Dirichlet-process-mixture regularised autoencoders, ablation variants, and local evaluation utilities.',
  homepage: 'https://peterponyu.github.io/',
  scportal: 'https://peterponyu.github.io/scportal/',
  github: 'https://github.com/PeterPonyu/PanODE-DPMM',
} as const;

export type BadgeConfig = {
  label: string;
  href?: string;
  enabled: boolean;
  disabledReason?: string;
};

export const BADGES = {
  code: {
    label: 'GitHub',
    href: SITE.github,
    enabled: true,
  } satisfies BadgeConfig,
  site: {
    label: 'This page',
    href: 'https://peterponyu.github.io/PanODE-DPMM/',
    enabled: true,
  } satisfies BadgeConfig,
} as const;

export const ROUTES = [
  {
    href: '/results',
    label: 'Package',
    number: '01',
    blurb: 'Python modules, benchmarks, and figure scripts.',
  },
  {
    href: '/methods',
    label: 'Install',
    number: '02',
    blurb: 'Editable install extras and optional dataset path variables.',
  },
  {
    href: '/evidence',
    label: 'Tests',
    number: '03',
    blurb: 'pytest, pre-commit, and the CI workflow.',
  },
  {
    href: '/claims',
    label: 'Scope',
    number: '04',
    blurb: 'Contents of the repository.',
  },
] as const;

export const PACKAGE_ROWS = [
  { path: 'models/', note: 'DPMM-regularised autoencoder variants and shared layers' },
  { path: 'eval_lib/', note: 'Portable evaluation helpers used by local runners' },
  { path: 'benchmarks/', note: 'Smoke and series runners for a caller-supplied .h5ad path' },
  { path: 'experiments/', note: 'Orchestration entry points for optional local jobs' },
  { path: 'refined_figures/', note: 'Figure scripts' },
  { path: 'model-arch-viewer/', note: 'Next.js viewer of the model architectures' },
  { path: 'tests/', note: 'Automated checks run by pytest and CI' },
] as const;

/** Unique infra binding per route. Shared chrome is chrome.dpmm-code-sheet only. */
export type PageBinding = {
  pageId: string;
  runnerId: string;
  dataId: string;
  lawId: string;
  sharedRunner: 'chrome.dpmm-code-sheet';
};

export const PAGE_BINDINGS = {
  home: {
    pageId: 'dpmm.page.code-home',
    runnerId: 'dpmm.runner.package-sheet',
    dataId: 'dpmm.data.repo-layout',
    lawId: 'dpmm.law.home',
    sharedRunner: 'chrome.dpmm-code-sheet',
  },
  results: {
    pageId: 'dpmm.page.package',
    runnerId: 'dpmm.runner.module-inventory',
    dataId: 'dpmm.data.tracked-python-tree',
    lawId: 'dpmm.law.package',
    sharedRunner: 'chrome.dpmm-code-sheet',
  },
  methods: {
    pageId: 'dpmm.page.install',
    runnerId: 'dpmm.runner.editable-extras',
    dataId: 'dpmm.data.pip-extras-dev-bio-graph',
    lawId: 'dpmm.law.caller-supplies-h5ad',
    sharedRunner: 'chrome.dpmm-code-sheet',
  },
  evidence: {
    pageId: 'dpmm.page.tests',
    runnerId: 'dpmm.runner.pytest-ci',
    dataId: 'dpmm.data.workflow-ci-yml',
    lawId: 'dpmm.law.tests',
    sharedRunner: 'chrome.dpmm-code-sheet',
  },
  claims: {
    pageId: 'dpmm.page.scope',
    runnerId: 'dpmm.runner.scope',
    dataId: 'dpmm.data.companion-copy',
    lawId: 'dpmm.law.scope',
    sharedRunner: 'chrome.dpmm-code-sheet',
  },
} as const satisfies Record<string, PageBinding>;
