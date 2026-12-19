// The page owns the look of a card; the agent only picks one.
type Props = { [key: string]: string };
type Card = { id: string; name: string; props: Props };

function OrderCard({ order_id, status }: Props) {
  return <div className="card">{order_id}: {status}</div>;
}
const CARDS: Record<string, typeof OrderCard> = {
  order_card: OrderCard,
};

export function Cards({ ui }: { ui: Card[] }) {  // stream.values.ui
  return ui.map((card) => {
    const Show = CARDS[card.name];               // unknown: nothing
    return Show ? <Show key={card.id} {...card.props} /> : null;
  });
}
