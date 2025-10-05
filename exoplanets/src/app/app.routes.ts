import { Routes } from '@angular/router';
import { HomeComponent } from './views/home/home.component';
import { FreemodeComponent } from './views/freemode/freemode.component';
import { DocsComponent } from './views/docs/docs.component';
import { AboutComponent } from './views/about/about.component';

export const routes: Routes = [
    { path: '', component: HomeComponent, },
    { path: 'free', component: FreemodeComponent, },
    { path: 'docs', component: DocsComponent, },
    { path: 'about', component: AboutComponent, },
];
