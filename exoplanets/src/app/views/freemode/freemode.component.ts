import { Component } from '@angular/core';
import { PreloaderComponent } from '../../shared/preloader/preloader.component';
import { HeaderComponent } from '../../shared/header/header.component';

@Component({
  selector: 'app-freemode',
  imports: [PreloaderComponent, HeaderComponent],
  templateUrl: './freemode.component.html',
  styleUrl: './freemode.component.scss'
})
export class FreemodeComponent {
    loading:boolean =false
}
