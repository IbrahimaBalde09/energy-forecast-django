from django import template

register = template.Library()


@register.filter
def duree(minutes):
    """Âge en minutes -> « 12 min », « 3 h 05 », « 2 j 4 h » (même format que le JavaScript du dashboard)."""
    if minutes is None:
        return "—"
    minutes = int(minutes)
    days, rest = divmod(minutes, 1440)
    hours, mins = divmod(rest, 60)
    if days:
        return f"{days} j {hours} h"
    if hours:
        return f"{hours} h {mins:02d}"
    return f"{mins} min"
