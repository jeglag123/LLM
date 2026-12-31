import { Hourglass } from "lucide-react";

export default function Placeholder({ title, desc, api }: { title: string; desc: string; api: string }) {
  return (
    <div className="flex h-full flex-col items-center justify-center gap-3 p-6 text-center">
      <Hourglass size={28} className="text-muted" aria-hidden />
      <h1 className="text-lg font-semibold">{title}</h1>
      <p className="max-w-md text-[13px] text-muted">{desc}</p>
      <code className="rounded bg-subtle px-2 py-1 text-[12px] text-muted">{api}</code>
    </div>
  );
}
