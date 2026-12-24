import PageShell from '@/components/PageShell';
import { PAGE_BINDINGS } from '@/lib/site';

const CLAIMS = PAGE_BINDINGS.claims;

export default function DpmmScopePage() {
  return (
    <PageShell title="Scope" kicker="Contents">
      <section className="scope-box">
        <h2>On this page</h2>
        <ul>
          <li>Installation of the Python package</li>
          <li>Directories of the repository</li>
          <li>Tests and CI</li>
        </ul>
      </section>
      <p>
        Citation: <code>CITATION.cff</code>.
      </p>
      <p className="sr-only" data-page-id={CLAIMS.pageId}>
        {CLAIMS.pageId} {CLAIMS.runnerId} {CLAIMS.dataId} {CLAIMS.lawId} {CLAIMS.sharedRunner}
      </p>
    </PageShell>
  );
}
