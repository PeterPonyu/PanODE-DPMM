import PageShell from '@/components/PageShell';
import { PACKAGE_ROWS, PAGE_BINDINGS } from '@/lib/site';

const RESULTS = PAGE_BINDINGS.results;

export default function DpmmPackagePage() {
  return (
    <PageShell title="Package" kicker="Directories">
      <p>
        The repository contains a Python package, benchmark runners, and figure scripts.
      </p>
      <dl className="pkg-list">
        {PACKAGE_ROWS.map((row) => (
          <div key={row.path} className="pkg-row">
            <dt>
              <code>{row.path}</code>
            </dt>
            <dd>{row.note}</dd>
          </div>
        ))}
      </dl>
      <p className="sr-only" data-page-id={RESULTS.pageId}>
        {RESULTS.pageId} {RESULTS.runnerId} {RESULTS.dataId} {RESULTS.lawId} {RESULTS.sharedRunner}
      </p>
    </PageShell>
  );
}
