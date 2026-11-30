from django.urls import path

from . import views

urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("healthz", views.healthz, name="healthz"),
    path("api/chat", views.api_chat, name="api_chat"),
    path("api/forecast", views.api_forecast, name="api_forecast"),
    path("api/explain", views.api_explain, name="api_explain"),
    path("api/dashboard-data", views.api_dashboard_data, name="api_dashboard_data"),
    path("prevision-long-terme/", views.longterm_page, name="longterm"),
    path("api/longterm-forecast", views.api_longterm_forecast, name="api_longterm_forecast"),
    path("api/longterm-explain", views.api_longterm_explain, name="api_longterm_explain"),
]
