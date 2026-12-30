"""The devices of the machine."""

from gbkfit_server.describe import devices
from gbkfit_server.describe.devices import find_devices


def test_the_devices_of_the_machine_start_with_its_processor():
    first, *cards = find_devices()
    assert (first.driver.type, first.name) == ('host', 'Processor')
    # The graphics cards that can be used come next, with the numbers of
    # CUDA
    assert [(card.driver.type, card.driver.device) for card in cards] == [
        ('cuda', i) for i in range(len(cards))]
    assert all(card.name and card.memory.total > 0 for card in cards)
    # The previews are on the first card by default
    assert [card.is_default for card in cards] == [
        i == 0 for i in range(len(cards))]
    assert first.is_default == (not cards)


def test_the_previews_are_on_the_processor_without_a_card(monkeypatch):
    monkeypatch.setattr(devices, 'find_cards', list)
    [processor] = find_devices()
    assert processor.is_default
