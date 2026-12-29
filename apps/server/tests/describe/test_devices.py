"""The devices of the machine."""

from gbkfit_server.describe.devices import find_devices


def test_the_devices_of_the_machine_start_with_its_processor():
    first, *cards = find_devices()
    assert (first.driver, first.name) == (dict(type='host'), 'Processor')
    # Its cards that can be used, if any, as CUDA numbers them
    assert [card.driver for card in cards] == [
        dict(type='cuda', device=i) for i in range(len(cards))]
    assert all(card.name and card.memory.total > 0 for card in cards)
